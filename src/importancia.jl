# =============================================================
#  importancia.jl — Importancia de variables con Random Forest y XGBoost (B4)
#  RF: reducción de impureza de Gini; XGBoost: ganancia media por división.
#  Se entrena con el entrenamiento imputado (los árboles no admiten missing);
#  no se normaliza con Min–Max porque un árbol corta por umbrales.
# =============================================================
using MLJ, DataFrames, Statistics, StatsBase, Plots

# Los mismos modelos que en la fase 6
nuevoRFImportancia()  = RandomForest(n_trees = N_ARBOLES_RF, max_depth = PROFUNDIDAD_RF, rng = 104)
nuevoXGBImportancia() = XGB()

"""
Importancia de cada variable de `nombres` (en ese orden), normalizada para que sume 1.
Las variables que el modelo no devuelve valen 0 (XGBoost solo da las que usa en algún árbol).
"""
function importanciaNormalizada(maq, nombres)
    d = Dict(feature_importances(maq))                          # variable => importancia
    v = [Float64(get(d, Symbol(n), 0.0)) for n in nombres]
    return v ./ sum(v)
end

"""Entrena `modelo` con (X, y) y devuelve su importancia normalizada."""
function importancia(modelo, X, y)
    maq = machine(modelo, X, y)
    fit!(maq, verbosity = 0)
    return importanciaNormalizada(maq, names(X))
end

"""Tabla de importancia global (una fila por variable), ordenada por la media de RF y XGBoost."""
function tablaImportancia(rf, xg, nombres)
    t = DataFrame(variable = nombres, rf = rf, xgb = xg)
    t.media = (t.rf .+ t.xgb) ./ 2
    return sort(t, :media, rev = true)
end

"""Matriz agregada (sensores o características × batches) como tabla para el log."""
tablaAgregada(A, etiquetas, bs) = hcat(DataFrame(fila = etiquetas), DataFrame(round.(A, digits = 3), "batch" .* string.(bs)))


"""
Importancia por batch: la columna j es la importancia de un modelo nuevo (`nuevo()`)
entrenado solo con las filas del batch bs[j]. Devuelve la matriz (128 × nº de batches) y bs.
"""
function importanciaPorBatch(nuevo, Ximp, y, batches)
    bs = sort(unique(batches))
    M  = reduce(hcat, [importancia(nuevo(), Ximp[batches .== b, :], y[batches .== b]) for b in bs])
    return M, bs
end

"""Posiciones de las k variables más importantes de un vector de importancias."""
topK(v, k) = sortperm(v, rev = true)[1:k]

"""
Estabilidad de cada batch frente a la importancia global: correlación de Spearman entre
los dos vectores y cuántas de las 10 variables más importantes comparten.
"""
estabilidad(M, bs, impGlobal) = DataFrame(
    batch        = bs,
    spearman     = [corspearman(M[:, j], impGlobal) for j in eachindex(bs)],
    top10Comunes = [length(intersect(topK(M[:, j], 10), topK(impGlobal, 10))) for j in eachindex(bs)])

# Las columnas van por sensor: S01 con sus 8 características, luego S02… (orden de NOMBRES_VARIABLES)
const NC = length(CARACTERISTICAS)

"""Importancia agregada por sensor (suma de sus 8 características): matriz 16 × columnas de M."""
porSensor(M) = reduce(vcat, [sum(M[(s - 1) * NC + 1 : s * NC, :], dims = 1) for s in 1:NUM_SENSORES])

"""Importancia agregada por tipo de característica (DR, absDR, EMA…): matriz 8 × columnas de M."""
porCaracteristica(M) = reduce(vcat, [sum(M[c:NC:end, :], dims = 1) for c in 1:NC])

"""Barras con las k variables más importantes según cada modelo (dos paneles) y la guarda."""
function figuraTopVariables(impG, k, archivo)
    t  = first(impG, k)                          # ya viene ordenado por la media de RF y XGBoost
    n  = nrow(t)
    lim = (0, 1.1 * max(maximum(t.rf), maximum(t.xgb)))     # mismo eje en los dos paneles
    p1 = bar(1:n, t.rf;  orientation = :horizontal, yticks = (1:n, t.variable), yflip = true, xlims = lim,
             legend = false, title = "Random Forest", xlabel = "Importancia normalizada")
    p2 = bar(1:n, t.xgb; orientation = :horizontal, yticks = (1:n, t.variable), yflip = true, xlims = lim,
             legend = false, title = "XGBoost", xlabel = "Importancia normalizada")
    p  = plot(p1, p2; layout = (1, 2), size = (1200, 600))
    mkpath(dirname(archivo)); savefig(p, archivo)
    return p
end

"""Mapa de calor de una matriz agregada (filas = sensores o características, columnas = batches)."""
function figuraMapa(A, etiquetasFilas, bs, titulo, archivo)
    p = heatmap(1:length(bs), 1:length(etiquetasFilas), A;
            xticks = (1:length(bs), string.(bs)),
            yticks = (1:length(etiquetasFilas), etiquetasFilas),
            yflip = true, color = :viridis, xlabel = "Batch", title = titulo, size = (800, 600))
    mkpath(dirname(archivo)); savefig(p, archivo)
    return p
end