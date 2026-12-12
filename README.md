# Lidar Façades (Edit-Laz-lab)

Application de bureau multiplateforme (Windows, Linux, macOS) pour :

- **lire des nuages LiDAR LAS et LAZ** ;
- **naviguer en 3D** dans le nuage (rotation, zoom, déplacement) ;
- faire des **coupes horizontales et verticales** (et les exporter en LAZ) ;
- **détecter les façades** (plans verticaux, RANSAC) ;
- **digitaliser vectoriellement** des plans de façade (lignes, polygones) et
  les exporter en **DXF R2010** (polylignes 3D) ou en **GeoJSON 3D**.

Interface : Qt (PySide6) avec une vue 3D VTK embarquée (pyvistaqt).

![Fenêtre principale](docs/gui.png)

## Installation

Python 3.10 ou plus récent est nécessaire.

```bash
git clone https://github.com/jeanmarie-prevost/Edit-Laz-lab.git
cd Edit-Laz-lab
python -m venv .venv
```

Activer l'environnement :

| Système | Commande |
|---|---|
| Windows (PowerShell) | `.venv\Scripts\Activate.ps1` |
| Linux / macOS | `source .venv/bin/activate` |

Puis :

```bash
pip install -r requirements.txt
```

Particularités par système :

- **Windows** : rien d'autre à installer (Python depuis python.org ou le Microsoft Store).
- **macOS** : utiliser le Python de python.org (ou Homebrew). Rien d'autre à installer.
- **Linux** : selon la distribution, Qt et VTK demandent quelques bibliothèques, par exemple sous Debian/Ubuntu :
  `sudo apt install libgl1 libegl1 libxkbcommon-x11-0 libxcb-cursor0 libdbus-1-3 libfontconfig1`

## Utilisation

```bash
python demo_data.py sample.laz    # nuage de test : bâtiment 20 × 12 × 9 m, ~205 000 points
python app.py                     # application graphique
python app.py sample.laz          # ouvre directement un fichier
```

Visionneuse 3D seule (sans le panneau Qt) :

```bash
python -m lidar_app.viewer sample.laz --facades
python -m lidar_app.viewer sample.laz --facades --screenshot vue.png   # rendu hors écran
```

### Déroulement type

1. **Ouvrir LAS/LAZ…** (Ctrl+O). Pour un très gros nuage, réglez « Garder 1 point sur N » avant d'ouvrir.
2. **Coupes** : choisissez le type (horizontale Z, verticale X = const ou Y = const), la position et l'épaisseur, puis **Appliquer**. « Exporter la coupe » écrit les points visibles en LAZ.
3. **Façades** : réglez la tolérance puis **Détecter les façades**. Chaque façade apparaît dans la liste (azimut, dimensions, nombre de points) et en couleur dans la vue 3D ; la façade sélectionnée est mise en évidence.
4. **Digitaliser** : double-cliquez une façade (ou bouton « Digitaliser la façade sélectionnée »). Une vue en élévation s'ouvre (u = horizontal le long du mur, Z = altitude) :
   - clic gauche : ajouter un sommet ;
   - clic droit ou Entrée : terminer l'entité ;
   - `p` / `l` : mode polygone / ligne ;
   - Retour arrière : supprimer le dernier sommet ; Échap : abandonner l'entité en cours ;
   - la barre d'outils permet de zoomer et se déplacer (désactivez l'outil pour reprendre la saisie).

   Validez avec **OK** : les entités sont converties en coordonnées réelles X/Y/Z et affichées dans la vue 3D.
5. **Exporter DXF / GeoJSON…** (Ctrl+E) : le format est choisi dans la boîte de dialogue. Les contours des façades peuvent être inclus. **Importer…** relit un DXF ou un GeoJSON.

### Clavier dans la vue 3D

| Touche | Action |
|---|---|
| `z` / `Z` | tranche horizontale : active, puis descend / monte d'un pas |
| `x` / `X` | coupe verticale X = const : active, puis −/+ un pas |
| `y` / `Y` | coupe verticale Y = const : active, puis −/+ un pas |
| `c` | nuage complet |
| `f` | façades affichées / masquées |
| Souris | gauche = rotation, molette = zoom, Maj + gauche (ou molette enfoncée) = déplacement |

Le pas de déplacement se règle dans le panneau (« Pas clavier », 0,5 m par défaut).

## Formats d'export

**DXF R2010** : polylignes 3D (`POLYLINE` / `VERTEX`) en coordonnées réelles, fermées pour les polygones, unités en mètres. Couches :

| Couche | Contenu | Couleur |
|---|---|---|
| `FACADES` | contours des façades détectées | vert (3) |
| `FACADE_LIGNES` | lignes digitalisées | rouge (1) |
| `FACADE_POLYGONES` | polygones digitalisés | bleu (5) |

**GeoJSON** : `LineString` et `Polygon` avec coordonnées 3D, propriétés `kind`, `layer`, `facade_id`. Lisible dans QGIS. Si le LAS contient un CRS (et que `pyproj` est installé), son WKT est ajouté dans un champ informatif `crs_wkt`.

## Paramètres de détection des façades

| Paramètre | Défaut | Rôle |
|---|---|---|
| Tolérance (`dist_thresh`) | 0,05 m | distance max d'un point au plan. À augmenter pour un nuage bruité ou une façade rugueuse (0,10–0,20 m). |
| Points min. (`min_inliers`) | 1000 (500 en API) | nombre minimal de points pour retenir une façade |
| Façades max. (`max_facades`) | 20 | nombre maximal de plans cherchés |

Les plans parallèles (écart < 5°) et proches (< 0,10 m) sont fusionnés. L'azimut affiché est celui de la normale tournée vers l'extérieur : 0° = nord (+Y), 90° = est (+X), 180° = sud, −90° = ouest.

## Tests

Les tests n'ont pas besoin d'écran :

```bash
python tests/test_core.py      # ou : python -m pytest tests
```

Ils couvrent la lecture LAZ, les coupes, la détection des 4 façades du nuage de démonstration, la cohérence des coordonnées 3D, la digitalisation, les allers-retours DXF et GeoJSON. Le rendu 3D et la fenêtre Qt sont aussi testés quand un contexte OpenGL est disponible (sinon ignorés). Ils tournent sur Windows, Linux et macOS via GitHub Actions.

## Organisation du code

| Fichier | Rôle |
|---|---|
| `app.py` | lance l'application graphique |
| `lidar_app/core.py` | lecture LAS/LAZ, coupes, détection des façades (RANSAC), repère u/v, GeoJSON |
| `lidar_app/dxf_io.py` | écriture / relecture DXF |
| `lidar_app/viewer.py` | scène 3D PyVista (`LidarScene`) et visionneuse autonome |
| `lidar_app/main_window.py` | fenêtre principale Qt |
| `lidar_app/digitize.py` | fenêtre de digitalisation 2D d'une façade |
| `demo_data.py` | générateur de nuage synthétique |
| `tests/test_core.py` | tests |

## Pistes

- digitalisation directement dans la vue 3D ;
- export Shapefile ;
- exécutable autonome (PyInstaller) ;
- propagation du CRS dans le DXF.
