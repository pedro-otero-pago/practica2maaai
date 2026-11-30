# =============================================================
#  proyecciones.jl — Visualización 2D: cada técnica se ajusta SOLO con
#  el entrenamiento (Ztrain, ya imputado y normalizado en la fase 3)
#  y se aplica después a test.
# =============================================================
using MLJ, Plots
import MLJMultivariateStatsInterface as MVS
import MLJModelInterface as MMI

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


const COLORES_CLASES = palette(:tab10)[1:6]   # un color fijo por clase en todas las figuras

"""
Dibuja la proyección 2D: un color por clase, círculos para train y triángulos
para test, y la guarda en `archivo`.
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
    return p
end


"""
Genera y guarda la figura 2D de cada técnica. Cada una se ajusta solo con train.
Si el ICA no converge con 2 componentes, se avisa y se sigue con las demás.
"""
function visualizarProyecciones(Ztrain, Ztest, ytrain, ytest, carpeta)
    tecnicas = [("PCA", () -> MVS.PCA(maxoutdim = 2)),
                ("LDA", () -> MVS.LDA(outdim = 2)),
                ("ICA", () -> ICAReintentos(outdim = 2))]
    for (nombre, nuevo) in tecnicas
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
end