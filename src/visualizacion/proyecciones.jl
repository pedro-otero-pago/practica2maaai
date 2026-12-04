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
En caso de que se pasen incluye las proyecciones de Zextra.
(mediciones que no han intervenido en el ajuste)
"""
function proyectar2D(modelo, Ztrain, Ztest, ytrain; Zextra = nothing)
    Xtr = MLJ.table(Ztrain)
    Xte = MLJ.table(Ztest)
    maq = modelo isa MMI.Supervised ? machine(modelo, Xtr, ytrain) : machine(modelo, Xtr)
    fit!(maq, verbosity = 0)
    Ptr = MLJ.matrix(MLJ.transform(maq, Xtr))
    Pte = MLJ.matrix(MLJ.transform(maq, Xte))
    Pex = Zextra === nothing ? nothing : MLJ.matrix(MLJ.transform(maq, MLJ.table(Zextra)))[:, 1:2]
    return Ptr[:, 1:2], Pte[:, 1:2], Pex
end


const COLORES_CLASES = palette(:tab10)[1:6]   # un color fijo por clase en todas las figuras

"""
Dibuja la proyección 2D: un color por clase, círculos para train y triángulos
para test, y la guarda en `archivo`.
Si 'Pout' se pasa, se marcan con una cruz negra.
"""
function dibujarProyeccion(Ptr, Pte, ytrain, ytest, titulo, archivo; Pout = nothing)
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
    if Pout !== nothing
        scatter!(p, Pout[:, 1], Pout[:, 2]; color = :black, marker = :xcross,
                 markersize = 6, label = "Defectuosas (eliminadas)")
    end
    mkpath(dirname(archivo))   # crea results/figuras/ si no existe
    savefig(p, archivo)
    
    if Pout !== nothing
        # Ampliación al rango de train y test (la figura completa queda aplastada por los outliers lejanos)
        P = vcat(Ptr, Pte)
        x0, x1 = extrema(P[:, 1]); y0, y1 = extrema(P[:, 2])
        mx = 0.1 * (x1 - x0); my = 0.1 * (y1 - y0)
        fuera = count(i -> !(x0 - mx <= Pout[i, 1] <= x1 + mx && y0 - my <= Pout[i, 2] <= y1 + my),
                      1:size(Pout, 1))
        pz = deepcopy(p)
        plot!(pz; xlims = (x0 - mx, x1 + mx), ylims = (y0 - my, y1 + my),
              title = titulo * "\nampliada: $fuera defectuosas fuera del recuadro")
        savefig(pz, replace(archivo, ".png" => "_zoom.png"))
    end
end


"""
Genera y guarda la figura 2D de cada técnica. Cada una se ajusta solo con train.
Isomap y LLE usan una submuestra de train para ajustarse y proyectan después train y test.
Las mediciones defectuosas ('Zdef') eliminadas en la limpieza, se proyectan sobre
Isomap (que las aisla de forma clara en caso de ser atípicas).
Si el ICA no converge con 2 componentes, se avisa y se sigue con las demás.
"""
function visualizarProyecciones(Ztrain, Ztest, ytrain, ytest, carpeta; Zdef = nothing)
    tecnicas = [("PCA", () -> MVS.PCA(maxoutdim = 2), false),
                ("LDA", () -> MVS.LDA(outdim = 2), false),
                ("ICA", () -> ICAReintentos(outdim = 2), false),
                ("Isomap", () -> IsomapProy(), true),
                ("LLE", () -> LLEProy(), false),
                ("t-SNE", () -> TSNEProy(), false)]
    for (nombre, nuevo, conDefectuosas) in tecnicas
        try
            modelo = nuevo()
            Ptr, Pte, Pex = proyectar2D(nuevo(), Ztrain, Ztest, ytrain; Zextra = conDefectuosas ? Zdef : nothing)
            titulo = hasproperty(modelo, :nsub) ? "$nombre (ajustado con $(modelo.nsub) puntos de train)" : "$nombre (ajustado con train)"
            dibujarProyeccion(Ptr, Pte, ytrain, ytest, titulo, joinpath(carpeta, lowercase(nombre) * ".png"); Pout = Pex)
            println(nombre, ": figura guardada")
        catch e
            occursin("converge", sprint(showerror, e)) || rethrow()
            println(nombre, ": no converge con 2 componentes, sin figura")
        end
    end
end