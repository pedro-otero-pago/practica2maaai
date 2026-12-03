# =============================================================
#  tsne.jl — t-SNE exacto como modelo de MLJ, solo para visualizar.
#  Se ajusta con una submuestra del entrenamiento (como Isomap y LLE) y
#  proyecta mediciones nuevas con los pesos de reconstrucción de sus
#  vecinos de train (aproximación: t-SNE no aprende una transformación).
# =============================================================
import MLJModelInterface as MMI
import NearestNeighbors as NN
using LinearAlgebra, Random, Statistics

"""
Afinidades P de t-SNE (simétricas, suman 1) para los puntos de `P` (d × n):
para cada punto, el ancho de la gaussiana se busca por bisección hasta que la
entropía de sus probabilidades vale log(perplejidad).
"""
function afinidadesTSNE(P, perplejidad)
    n  = size(P, 2)
    sq = vec(sum(P .^ 2, dims = 1))
    D2 = max.(sq .+ sq' .- 2 .* (P' * P), 0.0)       # distancias al cuadrado, n × n
    Pc = zeros(n, n)
    objetivo = log(perplejidad)
    for i in 1:n
        d = D2[:, i]
        d = d .- minimum(d[j] for j in 1:n if j != i) # desplazar: evita exp(-grande) = 0
        beta, lo, hi = 1.0, 0.0, Inf                 # beta = 1 / (2σ²)
        p = similar(d)
        for _ in 1:60
            p .= exp.(-beta .* d); p[i] = 0.0
            s = sum(p)
            H = log(s) + beta * sum(d .* p) / s      # entropía (nats)
            abs(H - objetivo) < 1e-5 && break
            if H > objetivo                          # demasiado ancha: estrechar
                lo = beta; beta = isinf(hi) ? 2beta : (beta + hi) / 2
            else                                     # demasiado estrecha: ensanchar
                hi = beta; beta = (beta + lo) / 2
            end
        end
        Pc[:, i] = p ./ sum(p)
    end
    return (Pc .+ Pc') ./ (2n)                       # simétrica y normalizada
end


"""
Coloca los n puntos en `outdim` dimensiones minimizando KL(P ‖ Q) por descenso
de gradiente, con exageración temprana, momento y ganancias adaptativas.
Devuelve las posiciones (n × outdim) y la KL final.
"""
function embeddingTSNE(Pa, outdim, iters, rng)
    n   = size(Pa, 1)
    Y   = 1e-4 .* randn(rng, n, outdim)        # inicio aleatorio muy cerca del origen
    vel = zeros(n, outdim)                     # paso anterior (momento)
    gan = ones(n, outdim)                      # ganancia de cada coordenada
    eta = max(200.0, n / 12)                   # tasa de aprendizaje
    Q   = similar(Pa)
    for t in 1:iters
        exag = t <= 250 ? 12.0 : 1.0
        mom  = t <= 250 ? 0.5 : 0.8
        sq  = vec(sum(Y .^ 2, dims = 2))
        num = 1 ./ (1 .+ max.(sq .+ sq' .- 2 .* (Y * Y'), 0.0))   # t de Student
        num[diagind(num)] .= 0.0
        Q  .= num ./ sum(num)
        L    = (exag .* Pa .- Q) .* num
        grad = 4 .* (vec(sum(L, dims = 2)) .* Y .- L * Y)
        gan .= ifelse.(sign.(grad) .!= sign.(vel), gan .+ 0.2, gan .* 0.8)
        gan .= max.(gan, 0.01)
        vel .= mom .* vel .- eta .* gan .* grad
        Y  .+= vel
        Y  .-= mean(Y, dims = 1)               # centrar (la KL no cambia al trasladar)
    end
    kl = sum(Pa .* log.((Pa .+ 1e-12) ./ (Q .+ 1e-12)))
    return Y, kl
end


mutable struct TSNEProy <: MMI.Unsupervised
    perplejidad::Float64
    outdim::Int
    iters::Int
    k::Int          # vecinos de train para colocar las mediciones nuevas
    nsub::Int       # tamaño de la submuestra de ajuste (la misma que Isomap y LLE)
    reg::Float64    # regularización de los pesos de reconstrucción
    semilla::Int
end
TSNEProy(; perplejidad = 30.0, outdim = 2, iters = 1000, k = 12, nsub = 2000, reg = 1e-3,
           semilla = 104) = TSNEProy(perplejidad, outdim, iters, k, nsub, reg, semilla)

function MMI.fit(m::TSNEProy, verbosity, X)
    P  = submuestraColumnas(MMI.matrix(X), m.nsub, m.semilla)     # d × ns
    Pa = afinidadesTSNE(P, m.perplejidad)
    Y, kl = embeddingTSNE(Pa, m.outdim, m.iters, MersenneTwister(m.semilla))
    fitresult = (P = P, arbol = NN.BruteTree(P), Y = Y)
    return fitresult, nothing, (kl = kl, puntosAjuste = size(P, 2))
end

"""
t-SNE no aprende una transformación: cada medición nueva se coloca como la
combinación de las posiciones de sus k vecinos de train, con los pesos con los
que esos vecinos la reconstruyen en el espacio original (como en LLE).
"""
function MMI.transform(m::TSNEProy, fr, X)
    Xn = permutedims(Float64.(MMI.matrix(X)))
    idxs, _ = NN.knn(fr.arbol, Xn, m.k, true)
    Y = zeros(size(Xn, 2), size(fr.Y, 2))
    for i in axes(Xn, 2)
        w = pesosReconstruccion(Xn[:, i], fr.P[:, idxs[i]], m.reg)
        Y[i, :] = vec(w' * fr.Y[idxs[i], :])
    end
    return MMI.table(Y)
end

MMI.input_scitype(::Type{<:TSNEProy})  = MMI.Table(MMI.Continuous)
MMI.output_scitype(::Type{<:TSNEProy}) = MMI.Table(MMI.Continuous)