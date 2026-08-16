##

This respository cointains the code to a custom CUDA Julia kernel. It is optimized for calculating the magnetic field of large sets of permanent magnets, modeled as dipole moment vectors, in any point in space.

##

As an application, the file B0.jl provides a full simulation of the magnetic field $B_0$ of the Open Source Imaging Initiative's (OSI²) OpenMRI.

## Primeros pasos

1. **Instalar Julia** — descargar e instalar desde
   https://julialang.org/downloads/. Para confirmar que quedó instalado,
   abrir una terminal y escribir:
   ```
   julia --version
   ```

2. **Requisito**: una computadora con GPU NVIDIA y sus drivers instalados.
   El simulador corre en la tarjeta gráfica, no funciona sin eso.

3. **Instalar lo que el simulador necesita** — abrir una terminal en esta
   misma carpeta y escribir:
   ```
   julia --project=. -e "using Pkg; Pkg.instantiate()"
   ```
   Este comando descarga automáticamente todo lo que el proyecto usa. La
   primera vez puede tardar varios minutos — es normal.

4. **Verificar que la GPU se detecta**:
   ```
   julia --project=. -e "using CUDA; println(CUDA.functional())"
   ```
   Tiene que imprimir `true`. Si da `false`, revisar los drivers de NVIDIA
   antes de seguir.

5. **Generar un dataset** — correr el script de ejemplo:
   ```
   julia --project=. scripts/generar_dataset.jl
   ```
   Ver la sección "Generar un dataset" más abajo para editar la grilla, la
   cantidad de muestras, etc.

6. **Uso interactivo (REPL)** — para probar cosas sin editar el script cada
   vez, abrir Julia con el proyecto activo:
   ```
   julia --project=.
   ```
   y adentro:
   ```julia
   include("simulate.jl")
   geometrias = [geom_grilla_xyz(:grid, -60:10:60, -60:10:60, -60:10:60),
                 geom_sensores_csv(:sens)]
   simular_dataset(
       name = "prueba", geometrias = geometrias,
       perturb_cfg = (kind=:both, sigma_deg=1f0, mu1=2.035f0, sigma1=0.1f0,
                      mu2=8.48f0, sigma2=0.85f0),
       n_samples = 10, seed_base = 0, out_dir = "data/datasets", verbose = true,
   )
   ```

## El kernel

Cada imán se modela como un dipolo puntual; el campo total en un punto es la
superposición de Biot-Savart sobre todos los dipolos. `_Bnu!` (`kernel.jl`)
es el kernel CUDA activo: un thread por punto de evaluación. `B0(R, P, M)` (`B0.jl`) es el
wrapper que sube a GPU, lanza el kernel y baja el resultado — recibe
posiciones/momentos y devuelve el campo, sin leer ni escribir archivos.

Dos guards en el kernel:
- **`R2_MIN`** (1 cm) — descarta la contribución de imanes a esa distancia
  o menos del punto de evaluación. El shimming no necesita el campo tan
  cerca de los imanes.
- **`B_MAX_T`** (60 mT) — acota la magnitud de `B` preservando la dirección,
  para que puntos muy cercanos a un imán (donde el modelo dipolar diverge
  como 1/r³) no contaminen el dataset.

## Convenciones

- **Unidades**: `R` y `P` en mm, `M` en A·m². `B0()` devuelve `B` en Tesla;
  `simular_dataset` lo escribe en mT en el HDF5.

- **Ejes**: `x = -r·sin(θ), y = r·cos(θ)`. El origen (0,0,0) está en el
  centro del resonador. El eje Y crece posterior→anterior; el eje Z crece de
  pies a cabeza; el eje X crece izquierda→derecha (regla de la mano derecha). 
  θ crece anterior→izquierda→posterior→derecha→anterior — visto
  desde los pies mirando hacia la cabeza, en sentido horario (simplemente por como se midio).
- **Layout de arrays**: `R`/`B` en `[n, 3]`, `P`/`M` en `[3, m]` (`n` = puntos
  de evaluación, `m` = imanes).

## Contrato HDF5 (v2)

Es la interfaz entre este repo y el de deep learning — lo único que los
conecta.

```
<name>.h5
├── geometria/
│   ├── <nombre>/
│   │   ├── B          (N, n, 3)  Float32 mT     # visto desde Python
│   │   ├── R          (n, 3)     Float32 mm
│   │   ├── meta/<k>                              # rangos con que se construyó
│   │   └── attrs: { kind }
│   └── ...
└── attrs: { n_samples, seed_base, perturb_<k>, t_<paso>_* }
```

`N` = número de muestras del dataset (una por cada configuración de imanes
perturbada, `attrs["n_samples"]`); `n` = número de puntos de esa geometría.
Cada geometría tiene su propio `n`, pero comparten el mismo `N`.

`HDF5.jl` escribe column-major (Julia), por eso `simulate.jl` declara
`(3, n, N)` y guarda `permutedims(B)` — Python, con `h5py`, lee `(N, n, 3)`
directo.

## Generar un dataset

Punto de entrada: `scripts/generar_dataset.jl`. Se corre desde la raíz del
repo, con el entorno de este proyecto activo:

```
julia --project=. scripts/generar_dataset.jl
```

El script es un ejemplo editable:

```julia
geometrias = [
    geom_grilla_xyz(:grid, -60:10:60, -60:10:60, -60:10:60),
    geom_sensores_csv(:sens),
]

simular_dataset(
    name        = "canon_v1",
    geometrias  = geometrias,
    perturb_cfg = (kind=:both, sigma_deg=1f0,
                   mu1=2.035f0, sigma1=0.1f0,
                   mu2=8.48f0,  sigma2=0.85f0),
    n_samples   = 50_000,
    seed_base   = 0,
    out_dir     = joinpath(@__DIR__, "..", "data", "datasets"),
    verbose     = true,
)
```

### Geometrías

Una `Geometria` es, simplemente, un conjunto de puntos donde evaluar el
campo — más un nombre y metadata de cómo se construyó
(`struct Geometria(name, R, kind, meta)`, en `geometry.jl`). Cada una que se
pasa en la lista `geometrias` sale como su propio grupo dentro del HDF5,
independiente de las demás.

**`geom_grilla_xyz(name, x, y, z)`** — grilla cartesiana: el producto de tres
rangos en mm, uno por eje, con sintaxis `start:step:stop`.

*Ejemplo: Grilla no uniforme*
```julia
geom_grilla_xyz(:grid, -60:5:60, -60:5:60, -100:20:100)  # XY fino, Z grueso
```

Otros builders disponibles en `geometry.jl`:

- **`geom_grilla_cilindrica(name, r, theta, z)`** — igual que la anterior
  pero en coordenadas cilíndricas: rangos de `r` (mm), `theta` (grados) y
  `z` (mm). Se convierte a xyz internamente con la convención del proyecto.
  
- **`geom_sensores_csv(name)`** — no arma una grilla, lee la posición real de
  los 180 sensores del hardware desde `data/coordenadas_sensores.csv` y las
  convierte a xyz mm. Columnas del CSV:
  - `r` — radio del sensor respecto al eje Z, en cm. Se convierte a mm.
  - `θ` — ángulo en grados, en el plano XY, según la convención
    de arriba (`x = -r·sin(θ), y = r·cos(θ)`).
  - `z` — posición a lo largo del eje Z, en cm, medida desde el borde del
    resonador (por construcción del CSV, no convención del proyecto). Antes de
    convertir a mm se le resta 22 para llevarlo al centro del resonador,
    que es el origen Z=0 del proyecto: `(z − 22) × 10`.
- **`geom_puntos(name, R)`** — builder genérico: recibe una matriz `[n,3]`
  xyz ya armada por quien llama. Para geometrías que no encajan en una
  grilla regular (una línea, una esfera, una nube de puntos arbitraria).

`scripts/generar_dataset.jl` usa grilla + sensores, la combinación que
consume el lado de deep learning (la grilla es lo que se reconstruye, los
sensores son la entrada del modelo).

### Otros parámetros

- **`perturb_cfg`** — cómo se perturba la configuración nominal de imanes en
  cada muestra: `kind` es `:rotation` (solo rota el momento en el plano XY),
  `:magnitude` (solo escala la magnitud) o `:both`. `sigma_deg` es la
  desviación angular de la rotación. `mu1/sigma1` y `mu2/sigma2` son la media
  y desviación del factor de escala para cada uno de los dos arreglos de
  imanes (1936 y 384 unidades respectivamente).
- **`n_samples`** / **`seed_base`** — cuántas muestras generar y desde qué
  semilla (las semillas usadas son `seed_base+1 .. seed_base+n_samples`).
- **`name`** / **`out_dir`** — el archivo sale en `out_dir/<name>.h5`.

Para datasets grandes que no conviene tener en un solo archivo,
`simular_dataset_chunked` (misma firma más `n_total`/`chunk_size`) parte la
generación en archivos `<name>_part01.h5`, `<name>_part02.h5`, ... resumibles:
si se corta a mitad de camino, correrlo de nuevo saltea los chunks que ya
existen.

Para estimar cuánto va a tardar un dataset grande antes de generarlo,
`benchmark_dataset` corre el mismo loop (perturbar + evaluar B0 por
geometría) sin escribir a disco, y devuelve un reporte de tiempos por paso.

### Salida

`out_dir/<name>.h5`, con un grupo `geometria/<nombre>/` por cada geometría:
`B` (campo, en mT, shape `(N, n, 3)` visto desde Python), `R` (posiciones de
esa geometría, en mm) y `meta/` (los rangos con que se construyó, si aplica).
Los atributos de la raíz incluyen `n_samples`, `seed_base`, la configuración
de perturbación usada, y el desglose de tiempos por paso.
