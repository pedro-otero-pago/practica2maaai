# =============================================================
#  proyecciones.jl — Visualización 2D.
#  PCA, LDA e ICA se ajustan con el entrenamiento (Ztrain, ya imputado y
#  normalizado en la fase 3) y se aplican después a test.
#  Isomap, LLE y t-SNE se ajustan con una submuestra del entrenamiento y se
#  representan solo esos puntos, en la posición que les da el propio método:
#  proyectar puntos nuevos con ellos sería una aproximación, no la solución
#  del método.
# =============================================================
using MLJ, Plots
import MLJMultivariateStatsInterface as MVS
import MLJModelInterface as MMI

const COLORES_CLASES = palette(:tab10)[1:6]   # un color fijo por clase en todas las figuras

"""
Ajusta `modelo` con Ztrain (y con ytrain si es supervisado, como LDA)
y devuelve las proyecciones 2D de train y de test.
"""
function proyectar2D(modelo, Ztrain, Ztest, ytrain)
    Xtr = MLJ.table(Ztrain)
    Xte = MLJ.table(Ztest)
    maq = modelo isa MMI.Supervised ? machine(modelo, Xtr, ytrain) : machine(modelo, Xtr)
    fit!(maq, verbosity = 0)
    Ptr = MLJ.matrix(MLJ.transform(maq, Xtr))
    Pte = MLJ.matrix(MLJ.transform(maq, Xte))
    return Ptr[:, 1:2], Pte[:, 1:2]
end

"""
Ajusta `modelo` (Isomap, LLE o t-SNE) con Ztrain y devuelve las coordenadas 2D
de los puntos con los que se ajustó (las del propio método) y sus filas en Ztrain.
"""
function incrustacionAjuste(modelo, Ztrain)
    maq = machine(modelo, MLJ.table(Ztrain))
    fit!(maq, verbosity = 0)
    fr = maq.fitresult
    return fr.Y[:, 1:2], fr.idx
end


"""
Dibuja la proyección 2D de PCA, LDA o ICA: un color por clase, círculos para
train y triángulos para test, y la guarda en `archivo`.
"""
function dibujarProyeccion(Ptr, Pte, ytrain, ytest, titulo, archivo)
    p = plot(title = titulo, xlabel = "Componente 1", ylabel = "Componente 2",
             legend = :outerright, size = (900, 600))
    for c in eachindex(NOMBRES_CLASES)   # clases 1..6 como números normales
        tr = ytrain .== c
        te = ytest  .== c
        scatter!(p, Ptr[tr, 1], Ptr[tr, 2]; color = COLORES_CLASES[c], marker = :circle,
                 markersize = 2, markerstrokewidth = 0, alpha = 0.4,
                 label = "$(NOMBRES_CLASES[c]) (train)")
        scatter!(p, Pte[te, 1], Pte[te, 2]; color = COLORES_CLASES[c], marker = :utriangle,
                 markersize = 4, markerstrokewidth = 0.5, markerstrokecolor = :black,
                 label = "$(NOMBRES_CLASES[c]) (test)")
    end
    mkpath(dirname(archivo))   # crea results/figuras/ si no existe
    savefig(p, archivo)
end

"""
Dibuja la incrustación de Isomap, LLE o t-SNE: solo los puntos de train con los que
se ajustó el método, un color por clase.
"""
function dibujarIncrustacion(Y, yAjuste, titulo, archivo)
    p = plot(title = titulo, xlabel = "Componente 1", ylabel = "Componente 2",
             legend = :outerright, size = (900, 600))
    for c in eachindex(NOMBRES_CLASES)
        s = yAjuste .== c
        scatter!(p, Y[s, 1], Y[s, 2]; color = COLORES_CLASES[c], marker = :circle,
                 markersize = 3, markerstrokewidth = 0, alpha = 0.6,
                 label = "$(NOMBRES_CLASES[c])")
    end
    mkpath(dirname(archivo))
    savefig(p, archivo)
end


"""
Genera y guarda la figura 2D de cada técnica.
PCA, LDA e ICA: ajuste con train y aplicación a test. Si el ICA no converge con
2 componentes, se avisa y se sigue con las demás.
Isomap, LLE y t-SNE: ajuste con una submuestra de train y figura solo con esos puntos.
"""
function visualizarProyecciones(Ztrain, Ztest, ytrain, ytest, carpeta)
    lineales = [("PCA", () -> MVS.PCA(maxoutdim = 2)),
                ("LDA", () -> MVS.LDA(outdim = 2)),
                ("ICA", () -> ICAReintentos(outdim = 2))]
    for (nombre, nuevo) in lineales
        try
            Ptr, Pte = proyectar2D(nuevo(), Ztrain, Ztest, ytrain)
            dibujarProyeccion(Ptr, Pte, ytrain, ytest, "$nombre (ajustado con train)",
                              joinpath(carpeta, lowercase(nombre) * ".png"))
            println(nombre, ": figura guardada")
        catch e
            occursin("converge", sprint(showerror, e)) || rethrow()
            println(nombre, ": no converge con 2 componentes, sin figura")
        end
    end

    variedades = [("Isomap", () -> IsomapProy()),
                  ("LLE",    () -> LLEProy()),
                  ("t-SNE",  () -> TSNEProy())]
    for (nombre, nuevo) in variedades
        Y, idx = incrustacionAjuste(nuevo(), Ztrain)
        dibujarIncrustacion(Y, ytrain[idx], "$nombre (submuestra de $(length(idx)) puntos de train)",
                            joinpath(carpeta, lowercase(nombre) * ".png"))
        println(nombre, ": figura guardada (", length(idx), " puntos de train)")
    end
end