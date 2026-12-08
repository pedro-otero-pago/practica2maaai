# ============================================================
#  Práctica 2 — MAAAI · main.jl
#  Ejecución: ver README (cmd /c "julia --project=environment scripts\main.jl > results\log.txt 2>&1")
# ============================================================

# --- 0. Entorno -------------------------------------------------
using Pkg
Pkg.activate(joinpath(@__DIR__, "..", "environment"))  
Pkg.instantiate()   # instala lo del Project.toml si falta
import NearestNeighbors as NN
using Statistics  

using Random
Random.seed!(104)

# --- Rutas --------------------------------------------------------
const RAIZ    = dirname(@__DIR__)
const DATOS   = joinpath(RAIZ, "data")
const RESULTS = joinpath(RAIZ, "results")
mkpath(RESULTS)

# --- Código del proyecto ------------------------------------------
# Se irá ampliando en cada bloque:
include(joinpath(RAIZ, "src", "datos.jl"))
include(joinpath(RAIZ, "src", "exploracion.jl"))
include(joinpath(RAIZ, "src", "preprocesado", "limpieza.jl"))
include(joinpath(RAIZ, "src", "preprocesado", "ausentes.jl"))
include(joinpath(RAIZ, "src", "preprocesado", "imputacion.jl"))
include(joinpath(RAIZ, "src", "preprocesado", "holdout.jl"))
include(joinpath(RAIZ, "src", "validacion.jl"))
include(joinpath(RAIZ, "src", "preprocesado", "minmax.jl"))
include(joinpath(@__DIR__, "..", "src", "modelos", "red.jl"))
include(joinpath(@__DIR__, "..", "src", "filtros", "anova.jl"))
include(joinpath(@__DIR__, "..", "src", "filtros", "mi.jl"))
include(joinpath(@__DIR__, "..", "src", "filtros", "correlacion.jl"))
include(joinpath(@__DIR__, "..", "src", "experimentos.jl"))
include(joinpath(@__DIR__, "..", "src", "modelos", "knn.jl"))
include(joinpath(@__DIR__, "..", "src", "filtros", "rfe.jl"))
include(joinpath(@__DIR__, "..", "src", "modelos", "svm.jl"))
include(joinpath(@__DIR__, "..", "src", "modelos", "reduccion.jl"))
include(joinpath(RAIZ, "src", "visualizacion", "variedades.jl"))
include(joinpath(RAIZ, "src", "visualizacion", "tsne.jl"))
include(joinpath(RAIZ, "src", "visualizacion", "proyecciones.jl"))
include(joinpath(@__DIR__, "..", "src", "modelos", "mlp.jl"))
include(joinpath(@__DIR__, "..", "src", "ensembles", "ensembles.jl"))
include(joinpath(@__DIR__, "..", "src", "modelos", "finales.jl"))
include(joinpath(@__DIR__, "..", "src", "ensembles", "votacion.jl"))
include(joinpath(RAIZ, "src", "importancia.jl"))
include(joinpath(RAIZ, "src", "estadistica.jl"))

# --- Utilidad para el log -----------------------------------------
function fase(n, titulo)
    println("\n", "="^60)
    println("FASE $n — $titulo")
    println("="^60)
end

# --- Fases (orden del enunciado) ----------------------------------
fase(1, "Carga y preparación de los datos")
datos = cargarDatos(DATOS) # Se aplica la carga de datos sin tratamiento
informeDatos(datos)

fase(2, "Análisis exploratorio")
println("Violaciones del signo esperado (celdas) por batch:")
show(stdout, violacionesSigno(datos); allrows = true, allcols = true)
println("\n\nResumen de violaciones (filas afectadas y sensores por fila):")
show(stdout, resumenViolaciones(datos); allrows = true)
println("\n\nCorrelación entre sensores gemelos (log absDR) por batch:")
show(stdout, correlacionGemelos(datos); allrows = true, allcols = true)
println("\n\nMediciones con ≥ 12 sensores sin respuesta:")
show(stdout, filasNoResponden(datos, 12); allrows = true)
println("\n\nVariables con ceros exactos: ", cerosPorVariable(datos))

println("\n\nabsDR como razón de resistencias:")
comprobacionAbsDR(datos)

println("\nEtanol, batch 2: respuesta (mediana absDR) por concentración")
show(stdout, respuestaPorConcentracion(datos, 2, 1, (1, 7, 15)); allrows = true)

println("\n\nEtanol a 10 ppmv: filas con algún sensor sin respuesta, por batch")
show(stdout, noRespuestaPorBatch(datos, 1, 10.0); allrows = true)

refVentana = datos[(datos.batch .== 2) .& (datos.clase .== 2) .& (datos.concentracion .== 250.0) .&
                   .!in.(datos.orden, Ref(825:833)), :]
println("\n\nVentana 825–833 frente a etileno 250 ppmv del batch 2 (absDR de los 16 sensores):")
show(stdout, compararConReferencia(datos, 825:833, refVentana, columnasDe("absDR")); allrows = true)
println("\n\nVentana 825–833: las 8 características de los sensores 3 y 4")
show(stdout, compararConReferencia(datos, 825:833, refVentana,
     vcat(["S03_$c" for c in CARACTERISTICAS], ["S04_$c" for c in CARACTERISTICAS])); allrows = true)

ref9894 = datos[(datos.batch .== 9) .& (datos.clase .== 6) .& (datos.concentracion .== 10.0) .&
                (datos.orden .!= 9894), :]
println("\n\nFila 9894 frente a tolueno 10 ppmv del batch 9:")
show(stdout, compararConReferencia(datos, [9894], ref9894, columnasDe("absDR")); allrows = true)

println("\n\nGemelos divergentes (absDR > 3 veces distinto), por batch y pareja:")
show(stdout, sort(combine(groupby(divergenciaGemelos(datos), [:batch, :pareja]), nrow => :filas,
     :orden => minimum => :desde, :orden => maximum => :hasta), [:batch, :pareja]); allrows = true)

println("\n\nFilas con formato alternativo (final del batch 10, en test) frente a filas normales")
println("del batch 10 con el mismo gas y concentración (absDR). Cocientes entre 1/3 y 3 → válidas:")
for cl in (4, 5)
    alt    = datos[datos.formatoAlternativo .& (datos.clase .== cl), :]
    refAlt = datos[(datos.batch .== 10) .& .!datos.formatoAlternativo .& (datos.clase .== cl) .&
                   in.(datos.concentracion, Ref(Set(alt.concentracion))), :]
    println("\nClase $cl ($(NOMBRES_CLASES[cl])): ", nrow(alt), " filas alternativas frente a ",
            nrow(refAlt), " de referencia")
    show(stdout, compararConReferencia(datos, alt.orden, refAlt, columnasDe("absDR")); allrows = true)
    println()
end 

limpio = eliminarDefectuosas(datos)
defectuosas = datos[.!in.(datos.orden, Ref(Set(limpio.orden))), :]
println("\nMediciones defectuosas eliminadas: ", nrow(datos) - nrow(limpio),
        " | Quedan: ", nrow(limpio))

println("\nCorrelación entre sensores gemelos tras la limpieza:")
show(correlacionGemelos(limpio); allrows = true, allcols = true)
println()

tablaNeg, absNeg = drNegativo(limpio)
println("\nDR negativo tras la limpieza (sensores afectados por batch, gas y concentración):")
show(tablaNeg; allrows = true, allcols = true, truncate = 0)
println("\nabsDR de esas $(length(absNeg)) celdas: mediana = $(round(median(absNeg), digits = 2)) | ",
        "rango = $(round.(extrema(absNeg), digits = 2))")

fase(3, "Tratamiento de valores perdidos")

# Análisis sobre los datos ORIGINALES (los 55 ceros), no sobre `limpio`
datosNA = marcarAusentes(datos)
pctVar, pctGlobal = porcentajeAusentes(datosNA)
println("Ausentes por variable:")
show(stdout, pctVar; allrows = true)
println("\n\nPorcentaje global de ausentes: ", round(pctGlobal, digits = 4), " %")
println("\nAusentes por batch:")
show(stdout, ausentesPorBatch(datosNA); allrows = true)
println("\n\nFilas con ausentes (eliminada = ya la quita la limpieza de la fase 2):")
show(stdout, filasConAusentes(datosNA); allrows = true)
println("\n\nPatrones de ausencia (variables que faltan a la vez):")
show(stdout, patronesAusentes(datosNA); allrows = true, truncate = 0)

# Regla fija, ANTES del holdout: los ceros que quedan tras la limpieza pasan a missing
limpio = marcarAusentes(limpio)
println("\n\nAusentes que quedan tras la limpieza: ", sum(ausentesPorFila(limpio)))

# Holdout definitivo: sobre los datos ya limpios (reglas fijas), antes de imputar
idxTrain, idxTest = holdoutTemporal(limpio)
println("\nHoldout: train = ", length(idxTrain), " | test = ", length(idxTest))
descripcionDataset(limpio, idxTrain, idxTest)
# Validación cruzada temporal de 5 folds (ventana creciente, solo sobre entrenamiento)
folds = foldsPorBatch(limpio.batch[idxTrain])
println("\nValidación cruzada temporal (ventana creciente): cada fold entrena solo con batches anteriores")
show(stdout, comprobarFolds(folds, limpio.batch[idxTrain], limpio.clase[idxTrain]); allrows = true)
println()

# Comprobación del imputador KNN (ajustado SOLO con entrenamiento)
Xtrain = limpio[idxTrain, NOMBRES_VARIABLES]
Xtest  = limpio[idxTest,  NOMBRES_VARIABLES]
maqImp = machine(ImputadorKNN(k = 5), Xtrain)
fit!(maqImp, verbosity = 0)
XtestImp = DataFrame(MLJ.transform(maqImp, Xtest))

println("\nImputador KNN (k = 5): ausentes en test antes = ", sum(ausentesPorFila(Xtest)),
        " | después = ", sum(ausentesPorFila(XtestImp)))

# Fila 13481 (tolueno 1 ppmv, en test): valor imputado frente a filas parecidas de entrenamiento
i = findfirst(==(13481), limpio.orden[idxTest])
trn = limpio[idxTrain, :]
sel = (trn.clase .== 6) .& (trn.concentracion .== 1.0)
println("S05_DR imputado en la fila 13481: ", round(XtestImp[i, :S05_DR], digits = 2),
        " | mediana de S05_DR en tolueno 1 ppmv (train): ", round(median(skipmissing(trn.S05_DR[sel])), digits = 2))

# Comprobación del Min-Max
XtrainImp = DataFrame(MLJ.transform(maqImp, Xtrain))
maqMM = machine(NormalizadorMinMax(), XtrainImp)
fit!(maqMM, verbosity = 0)
Ztrain = Matrix(DataFrame(MLJ.transform(maqMM, XtrainImp)))
Ztest = Matrix(DataFrame(MLJ.transform(maqMM, XtestImp)))
println("\nMin-Max, entrenamiento: mínimo = ", minimum(Ztrain), " | máximo = ", maximum(Ztrain))
println("Min-Max, test (fuera de [0, 1] por la deriva): mínimo = ",
        round(minimum(Ztest), digits = 3), " | máximo = ", round(maximum(Ztest), digits = 3))


fase(4, "Construcción de pipelines")
yTodo = categorical(limpio.clase)              # niveles comunes a entrenamiento y test
X = limpio[idxTrain, NOMBRES_VARIABLES]        # con los missing: se imputan dentro de la red
y = yTodo[idxTrain]
println("Red: imputador KNN (k = 5) → Min–Max → [filtro] → [reducción] → clasificador")
println("Validación: 5 folds temporales (ventana creciente) | Métricas: balanced_accuracy (selección) y accuracy")

fase(5, "Entrenamiento y evaluación de modelos")
println("KNN (K = 1, 10, 20) sin filtro y con filtros ANOVA y MI (k = 16, 32, 64):")
Random.seed!(104)
resKNN = experimentosKNN(X, y, folds)
show(resKNN[:, [:filtro, :configuracion, :balanced_acc, :accuracy]]; allrows = true, allcols = true, truncate = 0)
println()

println("\nSVM (C = 0.1, 0.5, 1.0) sin filtro y con RFE (k = 16, 32, 64):")
Random.seed!(104)
resSVM = experimentosSVM(X, y, folds)
show(resSVM[:, [:filtro, :configuracion, :balanced_acc, :accuracy]]; allrows = true, allcols = true, truncate= 0)

println("\nTest pareado (t de Student y Wilcoxon) entre las 5 mejores configuraciones de la SVM:")
mejoresSVM = sort(resSVM, :balanced_acc, rev = true)[1:5, :]
mejoresSVM.nombre = mejoresSVM.filtro .* " " .*
    replace.(mejoresSVM.configuracion, "filtro.k = " => "k=", ", clasificador.cost = " => " C=",
             "clasificador.cost = " => "C=")
show(compararModelos(mejoresSVM); allrows = true, allcols = true, truncate = 0)
graficoFolds(mejoresSVM, "SVM: 5 mejores configuraciones por fold", joinpath(RESULTS, "figuras", "folds_svm.png"))
println("\nFigura: results/figuras/folds_svm.png")

println("\nKNN(K = 10) con PCA, LDA e ICA:")
Random.seed!(104) # FastICA parte de una matriz aleatoria: fijamos una semilla fija para reproducir el log
resRed = experimentosReduccion(X, y, folds)
show(resRed[:, [:reduccion, :configuracion, :balanced_acc, :accuracy, :estado]]; allrows = true, allcols = true, truncate = 0)
println()

println("\nTest pareado (t de Student y Wilcoxon) entre las 5 mejores configuraciones de KNN")
println("(filtros de la tabla de KNN + reducciones con K = 10 que convergen):")
redOK = resRed[resRed.estado .== "ok", :]                        # sin las filas "no converge"
candidatosKNN = vcat(
    DataFrame(nombre        = resKNN.filtro .* " " .* replace.(resKNN.configuracion,
                                  "filtro.k = " => "k=", ", clasificador.K = " => " K=", "clasificador.K = " => "K="),
              balanced_acc  = resKNN.balanced_acc,
              balanced_fold = resKNN.balanced_fold),
    DataFrame(nombre        = redOK.reduccion .* " " .* replace.(redOK.configuracion, "reduccion." => "") .* " K=10",
              balanced_acc  = redOK.balanced_acc,
              balanced_fold = redOK.balanced_fold))
mejoresKNN = sort(candidatosKNN, :balanced_acc, rev = true)[1:5, :]
show(mejoresKNN[:, [:nombre, :balanced_acc]]; allrows = true, allcols = true, truncate = 0)
println()
show(compararModelos(mejoresKNN); allrows = true, allcols = true, truncate = 0)
graficoFolds(mejoresKNN, "KNN: 5 mejores configuraciones por fold", joinpath(RESULTS, "figuras", "folds_knn.png"))
println("\nFigura: results/figuras/folds_knn.png")

println("\nMLP ([50], [100], [100, 50]) sin filtro y con Pearson, Spearman y Kendall (k = 16, 32, 64):")
Random.seed!(104)
tMLP = @elapsed resMLP = experimentosMLP(X, y, folds)
show(resMLP[:, [:filtro, :configuracion, :balanced_acc, :accuracy]]; allrows = true, allcols = true, truncate = 0)
println("\nTiempo de los experimentos MLP: ", round(tMLP / 60, digits = 1), " min")

println("\nTest pareado (t de Student y Wilcoxon) entre las 5 mejores configuraciones del MLP:")
mejoresMLP = sort(resMLP, :balanced_acc, rev = true)[1:5, :]
mejoresMLP.nombre = mejoresMLP.filtro .* " " .*
    replace.(mejoresMLP.configuracion, "filtro.k = " => "k=", ", clasificador.builder.hidden = " => " ")
show(compararModelos(mejoresMLP); allrows = true, allcols = true, truncate = 0)
graficoFolds(mejoresMLP, "MLP: 5 mejores configuraciones por fold", joinpath(RESULTS, "figuras", "folds_mlp.png"))
println("\nFigura: results/figuras/folds_mlp.png")

println("\nEnsembles (Bagging KNN K = 5, AdaBoost 5 stumps, EvoTree η = 0.2), sin reducción y con PCA 95 %:")
Random.seed!(104)
tEns = @elapsed resEns = experimentosEnsembles(X, y, folds)
show(resEns[:, [:modelo, :reduccion, :configuracion, :balanced_acc, :accuracy]]; allrows = true, allcols = true, truncate = 0)
println("\nTiempo de los ensembles: ", round(tEns / 60, digits = 1), " min")

println("\nTest pareado entre los ensembles (Bag/Ada/Evo + nº de estimadores; SR = sin reducción):")
abrev = Dict("Bagging (KNN, K = 5)" => "Bag", "AdaBoost (stumps)" => "Ada", "EvoTree" => "Evo")
resEns.nombre = [abrev[r.modelo] * last(split(r.configuracion, " = ")) *
                 (r.reduccion == "Sin reducción" ? " SR" : " PCA") for r in eachrow(resEns)]
show(compararModelos(resEns); allrows = true, allcols = true, truncate = 0)
graficoFolds(resEns, "Ensembles: 10 configuraciones por fold", joinpath(RESULTS, "figuras", "folds_ensembles.png"))
println("\nFigura: results/figuras/folds_ensembles.png")

println("\nAdaBoost (5 stumps, sin reducción), acierto por clase en el fold 5 (batches 9–10):")
show(aciertoPorClase(RedClasificacion(clasificador = nuevoAdaBoost()), X, y, folds[5]); allrows = true)
println()

fase(6, "Validación experimental: Evaluación final en el conjunto de test")
println("Cinco mejores combinaciones y modelos compuestos, entrenados con todo el entrenamiento:")
yTest = yTodo[idxTest]
Random.seed!(104)
resFinal = evaluacionFinal(vcat(cincoMejores(), modelosCompuestos(folds)), X, y, Xtest, yTest)
show(resFinal; allrows = true, allcols = true, truncate = 0)
println()

fase(7, "Visualización de resultados")
println("Proyecciones 2D (PCA, LDA, ICA), ajustadas solo con el entrenamiento y aplicadas al test; Isomap, LLE y t-SNE (solo los puntos de la submuestra de ajuste):")
#
XdefImp = DataFrame(MLJ.transform(maqImp, defectuosas[:, NOMBRES_VARIABLES]))
Zdef = Matrix(DataFrame(MLJ.transform(maqMM, XdefImp)))
println("Mediciones defectuosas eliminadas (se analizan por su distancia al entrenamiento): ", size(Zdef, 1))
Random.seed!(104)
visualizarProyecciones(Ztrain, Ztest, y, yTest, joinpath(RESULTS, "figuras"))
println("Figuras en results/figuras/ (círculos = train, triángulos = test; Isomap, LLE y t-SNE solo con train)")
# Distancia de las defectuosas al vecino más cercano de train (espacio de 128 variables)
println("\nDistancia al vecino más cercano de train (espacio de 128 variables):")
arbolTr = NN.BruteTree(Matrix(Ztrain'))
distMin(Z) = [d[1] for d in NN.knn(arbolTr, Matrix(Z'), 1)[2]]
dTest = distMin(Ztest)
dDef = distMin(Zdef)
println("Distancia al vecino más cercano de train (mediana): test = ", round(median(dTest); digits = 3),
        " | defectuosas = ", round(median(dDef); digits = 3))
println("Defectuosas por encima del percentil 95 de test: ",
        count(>(quantile(dTest, 0.95)), dDef), " de ", length(dDef))
println("Defectuosas por encima del máximo de test: ",
        count(>(maximum(dTest)), dDef), " de ", length(dDef))
println()

println("\nSignificación de las variables: Random Forest (impureza de Gini) y XGBoost (ganancia),")
println("entrenados con el entrenamiento imputado; importancias normalizadas para que sumen 1.")
nombresVar = names(XtrainImp)
rfG = importancia(nuevoRFImportancia(),  XtrainImp, y)
xgG = importancia(nuevoXGBImportancia(), XtrainImp, y)
impG = tablaImportancia(rfG, xgG, nombresVar)
println("\nLas 20 variables más importantes (ordenadas por la media de ambos modelos):")
show(first(impG, 20); allrows = true, allcols = true, truncate = 0)
println("\n\nCorrelación de Spearman entre las importancias de RF y XGBoost: ", round(corspearman(rfG, xgG), digits = 3))

bT = limpio.batch[idxTrain]
Mrf, bs = importanciaPorBatch(nuevoRFImportancia,  XtrainImp, y, bT)
Mxg, _  = importanciaPorBatch(nuevoXGBImportancia, XtrainImp, y, bT)
println("\nEstabilidad entre batches, Random Forest (Spearman con la importancia global y variables comunes en el top 10):")
show(estabilidad(Mrf, bs, rfG); allrows = true)
println("\n\nEstabilidad entre batches, XGBoost:")
show(estabilidad(Mxg, bs, xgG); allrows = true)
println("\n\nVariables que XGBoost no usa en cada batch: ", vec(sum(Mxg .== 0, dims = 1)))

sensores = ["S$(lpad(s, 2, '0'))" for s in 1:NUM_SENSORES]
println("\nImportancia por sensor y batch (Random Forest):")
show(tablaAgregada(porSensor(Mrf), sensores, bs); allrows = true, allcols = true)
println("\n\nImportancia por tipo de característica y batch (Random Forest):")
show(tablaAgregada(porCaracteristica(Mrf), CARACTERISTICAS, bs); allrows = true, allcols = true)
println()

carpeta = joinpath(RESULTS, "figuras")
figuraTopVariables(impG, 20, joinpath(carpeta, "importancia_top20.png"))
figuraMapa(porSensor(Mrf), sensores, bs, "Importancia por sensor y batch (Random Forest)", joinpath(carpeta, "importancia_sensor_rf.png"))
figuraMapa(porSensor(Mxg), sensores, bs, "Importancia por sensor y batch (XGBoost)",       joinpath(carpeta, "importancia_sensor_xgb.png"))
figuraMapa(porCaracteristica(Mrf), CARACTERISTICAS, bs, "Importancia por característica y batch (Random Forest)", joinpath(carpeta, "importancia_caract_rf.png"))
println("Figuras de importancia en results/figuras/ (importancia_*.png)")

fase(8, "Análisis comparativo")
println("Cinco mejores combinaciones: balanced accuracy en validación cruzada (media de los 5 folds) frente a test:")
# Cada una de las cinco se eligió como la mejor de su tabla, así que su valor de CV es el máximo de esa tabla
cvMejor = [maximum(skipmissing(vcat(resKNN.balanced_acc, resRed.balanced_acc))),   # KNN, con filtros o reducciones
           maximum(resSVM.balanced_acc),
           maximum(resMLP.balanced_acc),
           maximum(resEns.balanced_acc[startswith.(resEns.modelo, "Bagging")]),
           maximum(resEns.balanced_acc[startswith.(resEns.modelo, "AdaBoost")])]
comparativa = DataFrame(modelo        = resFinal.modelo[1:5],
                        balanced_cv   = round.(cvMejor, digits = 3),
                        balanced_test = round.(resFinal.balanced_acc[1:5], digits = 3))
comparativa.diferencia = comparativa.balanced_test .- comparativa.balanced_cv
show(comparativa; allrows = true, allcols = true, truncate = 0)

println("\n\nTodos los modelos ordenados por balanced accuracy en test:")
show(sort(resFinal, :balanced_acc, rev = true); allrows = true, allcols = true, truncate = 0)
println()

fase(9, "Conclusiones parciales")
iMejor = argmax(resFinal.balanced_acc)
println("- Mejor modelo en test: ", resFinal.modelo[iMejor],
        " (balanced accuracy = ", round(resFinal.balanced_acc[iMejor], digits = 3), ")")
iCV = argmax(comparativa.balanced_cv)
println("- Mejor de las cinco combinaciones en validación cruzada: ", comparativa.modelo[iCV],
        " (", comparativa.balanced_cv[iCV], ")")
mejorBase = maximum(resFinal.balanced_acc[1:5])
superan   = resFinal.modelo[6:end][resFinal.balanced_acc[6:end] .> mejorBase]
println("- Modelos compuestos que superan en test a la mejor de las cinco combinaciones: ",
        isempty(superan) ? "ninguno" : join(superan, ", "))
println("- Estabilidad media de la importancia entre batches (Spearman con la global): RF = ",
        round(mean(estabilidad(Mrf, bs, rfG).spearman), digits = 2), " | XGBoost = ",
        round(mean(estabilidad(Mxg, bs, xgG).spearman), digits = 2))
S = porSensor(Mrf)
caida = vec(mean(S[:, bs .<= 5], dims = 2) .- mean(S[:, bs .>= 6], dims = 2))
s = argmax(caida)
println("- Sensor que más importancia pierde (RF, media de los batches 1–5 frente a 6–10): S", lpad(s, 2, '0'),
        " (", round(mean(S[s, bs .<= 5]), digits = 3), " → ", round(mean(S[s, bs .>= 6]), digits = 3), ")")