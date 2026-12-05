# =============================================================
#  variedades.jl — Isomap y LLE como modelos de MLJ, solo para visualizar
#  Se ajustan con una submuestra del entrenamiento (la matriz de Isomap es
#  n × n) proyectando solo estos puntos. `transform` (proyección de
#  mediciones nuevas) es una aproximación y no se usa para dibujar.
# =============================================================
import MLJModelInterface as MMI
import NearestNeighbors as NN
import Graphs
using LinearAlgebra, Random, Statistics

"""
Elige hasta `nsub` mediciones al azar (con un generador propio, sin tocar el
global) y devuelve la matriz d × ns: una columna por medición.
"""
function indicesSubmuestra(n, nsub, semilla)
    return n <= nsub ? collect(1:n) : sort(randperm(MersenneTwister(semilla), n)[1:nsub])
end

function submuestraColumnas(M, nsub, semilla)
    idx = indicesSubmuestra(size(M, 1), nsub, semilla)
    return permutedims(Float64.(M[idx, :])), idx
end

"""
k vecinos más cercanos (en `arbol`) de cada columna de `puntos`.
Con `quitarPropio` se excluye el propio punto (cuando se buscan vecinos de los
puntos con los que se construyó el árbol).
"""
function vecinosDe(arbol, puntos, k; quitarPropio = false)
    idxs, dists = NN.knn(arbol, puntos, quitarPropio ? k + 1 : k, true)
    if quitarPropio
        for i in eachindex(idxs)
            orden = findall(!=(i), idxs[i])[1:k]
            idxs[i]  = idxs[i][orden]
            dists[i] = dists[i][orden]
        end
    end
    return idxs, dists
end


# =============================================================
#  Isomap
# =============================================================
mutable struct IsomapProy <: MMI.Unsupervised
    k::Int          # vecinos del grafo (se sube solo si el grafo no es conexo)
    outdim::Int
    nsub::Int       # tamaño de la submuestra de ajuste
    semilla::Int
end
IsomapProy(; k = 10, outdim = 2, nsub = 2000, semilla = 104) = IsomapProy(k, outdim, nsub, semilla)

"""Grafo de los k vecinos más cercanos y matriz con las distancias de sus aristas."""
function grafoVecinos(arbol, P, k)
    ns = size(P, 2)
    idxs, dists = vecinosDe(arbol, P, k; quitarPropio = true)
    g = Graphs.SimpleGraph(ns)
    W = zeros(ns, ns)
    for i in 1:ns, (j, d) in zip(idxs[i], dists[i])
        Graphs.add_edge!(g, i, j)
        W[i, j] = d
        W[j, i] = d
    end
    return g, W
end

"""Distancia geodésica (camino mínimo por el grafo) entre todos los pares de puntos."""
function distanciasGeodesicas(g, W)
    ns = size(W, 1)
    G = zeros(ns, ns)
    for s in 1:ns
        G[:, s] = Graphs.dijkstra_shortest_paths(g, s, W).dists
    end
    return G
end

function MMI.fit(m::IsomapProy, verbosity, X)
    P, idx = submuestraColumnas(MMI.matrix(X), m.nsub, m.semilla)
    ns = size(P, 2)
    arbol = NN.BruteTree(P)

    k = m.k
    g, W = grafoVecinos(arbol, P, k)
    while !Graphs.is_connected(g) && k < min(ns - 1, m.k + 50)
        k = min(k + 5, ns - 1)      # grafo no conexo: hay distancias infinitas, se suben los vecinos
        g, W = grafoVecinos(arbol, P, k)
    end
    Graphs.is_connected(g) || error("Isomap: el grafo de vecinos no es conexo ni con k = $k")

    G  = distanciasGeodesicas(g, W)
    D2 = G .^ 2
    mu = vec(mean(D2, dims = 1))                         # media de cada columna
    B  = -0.5 .* (D2 .- mu .- mu' .+ mean(D2))           # doble centrado (MDS clásico)
    F  = eigen(Symmetric(B), (ns - m.outdim + 1):ns)     # solo los outdim autovalores mayores
    orden  = sortperm(F.values, rev = true)
    lambda = max.(F.values[orden], 1e-12)
    V      = F.vectors[:, orden]

    fitresult = (P = P, arbol = arbol, G = G, mu = mu, lambda = lambda, V = V, k = k, Y = V .* sqrt.(lambda)', idx = idx)
    return fitresult, nothing, (kUsado = k, puntosAjuste = ns)
end

"""
Proyección de mediciones nuevas: su distancia geodésica a cada punto del ajuste
es la mínima entre ir por cualquiera de sus k vecinos y seguir el grafo; con esas
distancias se aplica la misma transformación del MDS que a los puntos de ajuste.
"""
function MMI.transform(m::IsomapProy, fr, X)
    Xn = permutedims(Float64.(MMI.matrix(X)))      # d × N
    N  = size(Xn, 2)
    Y  = zeros(N, length(fr.lambda))
    for desde in 1:1000:N                          # por bloques, para no llenar la memoria
        hasta = min(desde + 999, N)
        idxs, dists = NN.knn(fr.arbol, Xn[:, desde:hasta], fr.k, true)
        for (b, i) in enumerate(desde:hasta)
            geo = vec(minimum(fr.G[idxs[b], :] .+ dists[b], dims = 1))
            Y[i, :] = vec(((fr.mu .- geo .^ 2)' * fr.V) ./ (2 .* sqrt.(fr.lambda))')
        end
    end
    return MMI.table(Y)
end

MMI.input_scitype(::Type{<:IsomapProy})  = MMI.Table(MMI.Continuous)
MMI.output_scitype(::Type{<:IsomapProy}) = MMI.Table(MMI.Continuous)


# =============================================================
#  LLE (Locally Linear Embedding)
# =============================================================
mutable struct LLEProy <: MMI.Unsupervised
    k::Int
    outdim::Int
    nsub::Int
    reg::Float64    # regularización del sistema local de pesos
    semilla::Int
end
LLEProy(; k = 12, outdim = 2, nsub = 2000, reg = 1e-3, semilla = 104) =
    LLEProy(k, outdim, nsub, reg, semilla)

"""Pesos (suman 1) con los que los vecinos `V` (d × k) reconstruyen mejor el punto `x`."""
function pesosReconstruccion(x, V, reg)
    Z = V .- x
    C = Z' * Z
    k = size(C, 1)
    traza = LinearAlgebra.tr(C)
    traza == 0 && return fill(1 / k, k)          # todos los vecinos coinciden con x
    w = (C + (reg * traza / k) * I) \ ones(k)
    return w ./ sum(w)
end

function MMI.fit(m::LLEProy, verbosity, X)
    P, idx = submuestraColumnas(MMI.matrix(X), m.nsub, m.semilla)
    ns = size(P, 2)
    arbol = NN.BruteTree(P)
    idxs, _ = vecinosDe(arbol, P, m.k; quitarPropio = true)

    W = zeros(ns, ns)
    for i in 1:ns
        W[i, idxs[i]] = pesosReconstruccion(P[:, i], P[:, idxs[i]], m.reg)
    end
    A = I - W
    F = eigen(Symmetric(A' * A), 1:(m.outdim + 1))    # los autovalores más pequeños
    Y = F.vectors[:, 2:end] .* sqrt(ns)               # el primero es constante: se descarta

    fitresult = (P = P, arbol = arbol, Y = Y, idx = idx)
    return fitresult, nothing, (puntosAjuste = ns,)
end

"""Una medición nueva se coloca como la combinación (con sus pesos de reconstrucción) de sus vecinos."""
function MMI.transform(m::LLEProy, fr, X)
    Xn = permutedims(Float64.(MMI.matrix(X)))
    N  = size(Xn, 2)
    idxs, _ = NN.knn(fr.arbol, Xn, m.k, true)
    Y = zeros(N, size(fr.Y, 2))
    for i in 1:N
        w = pesosReconstruccion(Xn[:, i], fr.P[:, idxs[i]], m.reg)
        Y[i, :] = vec(w' * fr.Y[idxs[i], :])
    end
    return MMI.table(Y)
end

MMI.input_scitype(::Type{<:LLEProy})  = MMI.Table(MMI.Continuous)
MMI.output_scitype(::Type{<:LLEProy}) = MMI.Table(MMI.Continuous)