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

## Installation avec les installateurs (le plus simple)

Les installateurs sont dans la page [Releases](https://github.com/jeanmarie-prevost/Edit-Laz-lab/releases) du dépôt. Ils contiennent tout (Python, Qt, VTK) : rien d'autre à installer. Après installation, « Lidar Façades » apparaît dans le menu des applications avec son icône.

| Système | Fichier | Installation |
|---|---|---|
| Windows 10/11 (64 bits) | `LidarFacades-x.y.z-Windows-Setup.exe` | double-cliquer ; raccourcis menu Démarrer et bureau (option), désinstallation par Paramètres > Applications. Windows SmartScreen peut afficher « Windows a protégé votre ordinateur » : cliquer sur *Informations complémentaires* puis *Exécuter quand même* (l'installateur n'est pas signé). |
| Ubuntu / Debian | `lidar-facades_x.y.z_amd64.deb` | `sudo apt install ./lidar-facades_x.y.z_amd64.deb` ; désinstallation : `sudo apt remove lidar-facades`. Lancement aussi par `lidar-facades fichier.laz`. |
| Autres Linux | `LidarFacades-x.y.z-x86_64.AppImage` | rendre exécutable (`chmod +x`) puis double-cliquer. Si rien ne se passe sous Ubuntu 22.04 ou plus récent : `sudo apt install libfuse2t64` (ou `libfuse2`). |
| macOS (Apple Silicon M1 à M4) | `LidarFacades-x.y.z-macOS-arm64.dmg` | ouvrir le .dmg et glisser « Lidar Façades » dans Applications. Au premier lancement, macOS bloque une app non signée par Apple : clic droit sur l'app > *Ouvrir* > *Ouvrir*, ou Réglages Système > Confidentialité et sécurité > *Ouvrir quand même*. |

Les installateurs sont construits par GitHub Actions (`.github/workflows/installers.yml`) :

- pour publier une version : mettre à jour `__version__` dans `lidar_app/__init__.py`, puis créer et pousser un tag, par exemple `git tag v0.1.0 && git push origin v0.1.0`. La Release est créée automatiquement avec les trois installateurs ;
- pour un essai sans publier : onglet *Actions* > *installateurs* > *Run workflow*, les fichiers sont téléchargeables dans les *Artifacts* du run.

Construction locale (sur le système visé) :

```bash
pip install -r requirements.txt pyinstaller
pyinstaller packaging/lidar_facades.spec --noconfirm      # → dist/LidarFacades
bash packaging/linux/build_linux.sh dist/LidarFacades 0.1.0 installers    # Linux : .deb + AppImage
bash packaging/macos/build_dmg.sh "dist/Lidar Façades.app" 0.1.0 installers   # macOS : .dmg
iscc packaging\windows\lidar_facades.iss                    # Windows : Inno Setup 6
```

L'icône est générée par `python packaging/make_icons.py` (PNG, ICO, ICNS dans `packaging/icons/`).

## Installation depuis les sources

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

1. **Ouvrir LAS/LAZ…** (Ctrl+O). Une barre de progression s'affiche (bouton Annuler). Voir « Gros fichiers » ci-dessous.
2. **Coupes** : choisissez le type (horizontale Z, verticale X = const ou Y = const), la position et l'épaisseur, puis **Appliquer**. « Exporter la coupe » écrit les points visibles en LAZ.
3. **Façades** : réglez la tolérance puis **Détecter les façades**. Chaque façade apparaît dans la liste (azimut, dimensions, nombre de points) et en couleur dans la vue 3D ; la façade sélectionnée est mise en évidence.
4. **Digitaliser** : double-cliquez une façade (ou bouton « Digitaliser la façade sélectionnée »). Une vue en élévation s'ouvre (u = horizontal le long du mur, Z = altitude) :
   - clic gauche : ajouter un sommet ;
   - clic droit ou Entrée : terminer l'entité ;
   - `p` / `l` : mode polygone / ligne ;
   - Retour arrière : supprimer le dernier sommet ; Échap : abandonner l'entité en cours ;
   - la barre d'outils permet de zoomer et se déplacer (désactivez l'outil pour reprendre la saisie).

   Validez avec **OK** : les entités sont converties en coordonnées réelles X/Y/Z et affichées dans la vue 3D.

   Les points affichés ne sont pas seulement ceux du plan détecté : toute la **bande de relief** autour de la façade est gardée, colorée par profondeur (voir « Relief des façades »).
5. **Exporter DXF / GeoJSON…** (Ctrl+E) : le format est choisi dans la boîte de dialogue. Les contours des façades peuvent être inclus. **Importer…** relit un DXF ou un GeoJSON.

### Clavier dans la vue 3D

| Touche | Action |
|---|---|
| `z` / `Z` | tranche horizontale : active, puis descend / monte d'un pas |
| `x` / `X` | coupe verticale X = const : active, puis −/+ un pas |
| `y` / `Y` | coupe verticale Y = const : active, puis −/+ un pas |
| `c` | nuage complet |
| `f` | façades affichées / masquées |
| `h` | vue Accueil (ISO Sud-Ouest) |
| Échap | annule la saisie de points (SCU 3 points) |
| Souris | gauche = rotation, molette = zoom, Maj + gauche (ou molette enfoncée) = déplacement |

Le pas de déplacement se règle dans le panneau (« Pas clavier », 0,5 m par défaut).

### Cube de navigation

Un cube est affiché en haut à droite de la vue 3D, comme dans les logiciels de CAO. Il tourne avec la caméra ; la zone survolée s'éclaire en bleu et son nom s'affiche dans la barre d'état.

- clic sur une **face** (HAUT, BAS, AVANT, ARRIERE, GAUCHE, DROITE) : vue orthogonale ;
- clic sur une **arête** : vue à 45° entre deux faces ;
- clic sur un **coin** : vue isométrique.

La vue est recadrée sur le nuage à chaque clic. Menu **Vue** : vues standard nommées, vue Accueil (`h`), projection parallèle (utile pour les vues de face), affichage du cube. Convention : AVANT = côté −Y (on regarde vers le Nord), DROITE = côté +X. Les faces du cube suivent le **SCU courant**.

### SCU (système de coordonnées utilisateur)

L'icône SCU (X rouge, Y vert, Z bleu) est posée à l'origine du SCU, ou au coin du nuage en SCG. Panneau **SCU** :

| Bouton | SCU obtenu |
|---|---|
| SCG | système général (coordonnées du fichier) |
| 3 points… | cliquez dans la vue 3D l'origine, un point sur l'axe X, puis un point du plan XY côté Y positif (le point du nuage le plus proche est pris) |
| Origine / rotation… | origine saisie au clavier et rotation autour de Z |
| Sur la façade (plan) | X le long de la façade sélectionnée, Z vertical, origine au pied du coin gauche : vu de dessus la façade est en bas, la vue AVANT la montre de face |
| Sur la façade (élévation) | plan XY = plan de la façade (Y vers le haut, Z vers l'extérieur) |

Le SCU sert à :

- **coupes** : la tranche Z est parallèle au plan XY du SCU, les coupes X et Y à ses plans verticaux ; les positions sont en coordonnées SCU. Avec un SCU sur une façade, la coupe Y découpe le mur dans son épaisseur et la coupe X le traverse perpendiculairement ;
- **digitalisation** : « Digitaliser sur la coupe courante (SCU) » ouvre la coupe à plat (coupe Z : vue en plan ; coupe Y : élévation vue de l'avant ; coupe X : vue de droite ; nuage complet : plan XY du SCU). Les entités sont replacées en 3D sur le plan de coupe ;
- **export** : par défaut les coordonnées restent réelles (SCG) et le SCU est enregistré dans le DXF comme SCU nommé `LIDAR_…` (rappel dans AutoCAD par `SCU` › Nommé, ou `GESTSCU`). La case « Coordonnées exportées dans le SCU courant » écrit au contraire les coordonnées locales (le CRS n'est alors pas mis dans le GeoJSON).

Changer de SCU passe la vue en plan du SCU. Le SCU revient au SCG à l'ouverture d'un nouveau fichier.

## Gros fichiers

L'application est prévue pour des nuages de plusieurs dizaines de millions de points :

- **Lecture par blocs** de 2 millions de points : seuls les tableaux utiles (X/Y/Z, couleurs, classes, intensité) sont gardés en mémoire, environ 60 octets par point chargé.
- **Points max. chargés** (20 millions par défaut) : au-delà, le fichier est automatiquement sous-échantillonné à la lecture (1 point sur N) et le panneau indique combien de points ont été chargés. Mettez 0 pour tout charger si le poste a assez de mémoire (20 M points ≈ 1,2 Go ; 100 M ≈ 6 Go).
- **Garder 1 point sur N** : sous-échantillonnage manuel, cumulé avec la limite précédente.
- **Affichage** : 2 millions de points au plus dans la vue 3D (décimation régulière), le reste sert aux coupes et à la détection.
- **Détection des façades** : faite sur un tirage aléatoire de 1 million de points au plus ; « Points min. » se compte sur cet échantillon.

Mesuré sur un nuage de 40 millions de points (LAZ de 180 Mo) : ouverture en 4 s avec 1,5 Go de mémoire au pic (contre 4,2 Go auparavant), détection des façades en 1 s (contre 34 s).

## Formats d'export

**DXF R2010** : polylignes 3D (`POLYLINE` / `VERTEX`) en coordonnées réelles, fermées pour les polygones, unités en mètres. Couches :

| Couche | Contenu | Couleur |
|---|---|---|
| `FACADES` | contours des façades détectées | vert (3) |
| `FACADE_LIGNES` | lignes digitalisées | rouge (1) |
| `FACADE_POLYGONES` | polygones digitalisés | bleu (5) |
| `FENETRES`, `PORTES`, `BALCONS`, `CORNICHES`, `MODENATURE`, `DESCENTES_EP`, `DIVERS` | éléments dessinés dans la tranche 3D (calque au choix, nom libre possible) | cyan (4), magenta (6), orange (30), jaune (2), gris (8), bleu clair (140), blanc (7) |

**GeoJSON** : `LineString` et `Polygon` avec coordonnées 3D, propriétés `kind`, `layer`, `facade_id`. Lisible dans QGIS. Si le LAS contient un CRS (et que `pyproj` est installé), son WKT est ajouté dans un champ informatif `crs_wkt`.

## Paramètres de détection des façades

| Paramètre | Défaut | Rôle |
|---|---|---|
| Tolérance (`dist_thresh`) | 0,05 m | distance max d'un point au plan. À augmenter pour un nuage bruité ou une façade rugueuse (0,10–0,20 m). |
| Points min. (`min_inliers`) | 1000 (500 en API) | nombre minimal de points pour retenir une façade (comptés sur l'échantillon de détection) |
| Façades max. (`max_facades`) | 20 | nombre maximal de plans cherchés |

Un plan n'est retenu que si ses points couvrent au moins la moitié de sa hauteur, ce qui élimine les bandes de sol et de toit alignées par hasard dans les nuages denses. Les plans parallèles (écart < 5°) et proches (< 0,10 m) sont fusionnés. L'azimut affiché est celui de la normale tournée vers l'extérieur : 0° = nord (+Y), 90° = est (+X), 180° = sud, −90° = ouest.

## Relief des façades (fenêtres, vitrages, petits bois…)

La détection RANSAC ne garde que les points à moins de la tolérance (5 cm) du plan du mur : c'est voulu, pour trouver le plan proprement. Mais les détails sont devant ou derrière ce plan : tableaux et vitrages en retrait de 15 à 30 cm, petits bois, appuis et corniches en saillie. Pour les voir, la fenêtre de digitalisation reprend dans le **nuage complet** tous les points d'une bande autour du plan et calcule leur **profondeur** : négative = en retrait (vers l'intérieur), positive = en saillie.

Réglages dans le panneau Façades de la fenêtre principale :

| Réglage | Défaut | Rôle |
|---|---|---|
| Relief : devant | 0,30 m | points gardés devant le mur (appuis, corniches, volets, balcons : jusqu'à 1,5 m) |
| Relief : derrière | 0,50 m | points gardés derrière le mur (tableaux, vitrages, petits bois ; augmenter pour un mur épais) |

Réglages dans la fenêtre de digitalisation (panneau de gauche) :

| Réglage | Rôle |
|---|---|
| Mode | points gris, points colorés par profondeur, **carte de relief** (raster, par défaut), relief + ombrage, ombrage seul |
| Échelle retrait / saillie | profondeurs des couleurs extrêmes (bleu = retrait, jaune = nu du mur, rouge = saillie). Resserrer (±0,05 m) pour voir des moulures, élargir pour des balcons |
| Masquer ce qui sort de l'échelle | isole une couche, par ex. −0,40 à −0,15 m pour ne voir que les vitrages et petits bois |
| Taille des points | grossit les points en mode points et dans la coupe |
| Résolution raster | taille des cellules de la carte de relief, calculée d'après la densité du nuage ; plus petite = plus fin mais plus de trous |
| Valeur par cellule | surface avant (ce qu'on voit de l'extérieur), moyenne, ou fond (le plus en retrait : vitrages derrière les petits bois) |
| Combler les trous | bouche les cellules vides isolées |
| Exagération / direction de l'ombrage | l'ombrage révèle des reliefs de quelques centimètres ; exagérer de 3 à 20 × |
| Coupe horizontale | affiche sous l'élévation une coupe vue de dessus à la hauteur Z choisie (Maj+clic dans l'élévation pour la placer) : on y lit directement la profondeur des tableaux et des vitrages |
| Profondeur des sommets saisis | sur le plan (0), profondeur fixe (ex. −0,20 m), ou automatique d'après les points autour du clic (médiane, le plus en avant ou le plus en retrait) : les sommets sont placés en 3D à cette profondeur |

### Haute résolution pour une digitalisation fine

| Réglage | Rôle |
|---|---|
| Résolution raster (jusqu'à 0,002 m) | finesse de la carte de relief à l'écran, par défaut la moitié de l'espacement des points. Les cellules sans point sont remplies depuis les points voisins (sur environ un espacement) : bords nets, pas de gros carrés, et les vrais vides restent vides |
| Points affichés max. | par défaut tous les points de la bande (jusqu'à 1 million) en mode points ; augmenter pour les nuages très denses |
| **Image HD…** (en haut à droite) | enregistre la vue actuelle, zoom compris, en PNG, PDF ou SVG avec la largeur choisie en pixels (6000 par défaut, jusqu'à 30 000), quelle que soit la taille de la fenêtre. La carte de relief est recalculée pour l'image (une cellule par pixel, 2 mm au plus fin). Le DPI règle la taille des textes. Le bouton disquette de la barre matplotlib, lui, reste à la taille de l'écran |
| Rendu orthoimage, pixel orthoimage + **Exporter l'orthoimage TIFF / PNG + calage…** | image de la façade entière, 1 pixel = la taille choisie (1 mm par défaut), avec fichier de calage `.tfw` / `.pgw` (u le long de la façade en X, Z en Y, en mètres). Rendu **Comme l'aperçu** (défaut) : même palette et même échelle que la vue à l'écran, chaque point agrandi (« Taille des points », auto = 2,5 fois l'espacement des points) pour qu'il ne reste pas de trous ; si le nuage est très peu dense, le fond est rendu à un pixel plus gros puis les points sont redessinés à la taille fine. Option « Exporter aussi la légende » : barre de couleurs dans un PNG `_legende.png` à côté. Rendu **Points bruts** : chaque point colore son pixel, sans interpolation, fond transparent (canal alpha, ou blanc si on décoche « Fond transparent »), comme un rendu de nuage vu de face ; si plusieurs points tombent dans le pixel, le plus en avant l'emporte (« Valeur par cellule » = fond : le plus en retrait). Rendu **Carte remplie** : la carte de relief du mode d'affichage actuel. Le DPI enregistré correspond à l'échelle 1:1 (1 mm → 25,4 DPI) : insérée à sa taille dans un logiciel de DAO, l'image a ses dimensions réelles en millimètres |
| Palette | arc-en-ciel par défaut (nu du mur bleu, retraits cyan, vert, jaune puis rouge), bleu/jaune/rouge, turbo, viridis, niveaux de gris |
| Combler les trous = 0 | carte de relief à l'écran sans aucun remplissage (pixels bruts) |

Pour une orthoimage à 1 mm sans trous, il faut environ un point par millimètre carré (un million de points par m²) sur la façade, et charger le nuage sans sous-échantillonnage : augmentez « Points max. chargés » à l'ouverture si le fichier dépasse 20 millions de points (sinon un point sur deux ou trois est écarté et l'image à 1 mm se remplit de blanc).

La finesse réelle reste limitée par la densité du nuage : avec un point tous les 2 cm, un pixel de 5 mm montre les bords plus nettement mais n'invente pas de détail plus petit que 2 cm.

Les entités saisies hors du plan portent une propriété `profondeur` (ou `profondeur_min` / `profondeur_max`) dans le GeoJSON. La digitalisation sur une coupe X/Y/Z du SCU colore aussi les points selon leur distance au plan de coupe.

Enfin, un petit plan parallèle à une façade, à moins de 0,6 m d'elle et avec moins d'un quart de ses points (plan des vitrages, garde-corps) n'est plus compté comme une façade à part : il fait partie du relief de la façade principale.

Pour essayer : `python demo_data.py relief.laz --relief` crée un bâtiment avec vitrages en retrait de 20 cm, petits bois et appuis saillants de 5 cm.

## Dessin DXF dans la tranche 3D d'une façade

Au lieu de digitaliser sur l'image à plat, on peut dessiner directement dans le nuage, en 3D, sur une **tranche** qui ne garde que la façade et son épaisseur. Panneau **Tranche 3D de façade : dessin DXF dans le nuage** :

1. Sélectionnez une façade détectée, réglez « Relief : devant » et « Relief : derrière » (panneau Façades) puis **Isoler la tranche**. Seuls les points de cette bande restent affichés, colorés par profondeur avec la même palette et la même échelle que les orthoimages PNG/TIFF (arc-en-ciel : mur bleu, retraits vers le cyan, le jaune puis le rouge). La vue se place face au mur, en projection parallèle.
2. Réglez au besoin la **palette**, l'**échelle** (de / à, bouton Auto) et la **taille des points**.
3. Cochez **Dessiner dans la vue 3D**, choisissez l'entité (polygone fermé ou polyligne ouverte) et le **calque** (`FENETRES`, `PORTES`, `BALCONS`…, ou un nom libre).
4. Dessinez :
   - clic gauche : sommet **accroché au point du nuage** sous le curseur (coordonnées réelles X, Y, Z du point, affichées dans la barre d'état avec sa profondeur) ;
   - clic droit ou Entrée : terminer l'entité ; un clic sur le premier sommet ferme aussi le polygone ;
   - Retour arrière : annuler le dernier sommet (puis rouvrir l'entité précédente) ; Échap : abandonner l'entité en cours ;
   - glisser avec le bouton gauche, la molette ou Maj + gauche garde la rotation, le zoom et le déplacement : on peut tourner autour de la façade pour viser un tableau, un appui ou un vitrage.
5. **Exporter DXF / GeoJSON…** : les entités sont écrites en polylignes 3D, en coordonnées réelles, sur leur calque.

Options de saisie :

| Option | Rôle |
|---|---|
| Accrochage | « point visible » : le point le plus proche de la caméra sous le curseur (la surface que l'on voit) ; « le plus proche du curseur » : le point le plus près du rayon visé, quelle que soit sa profondeur |
| Rayon d'accrochage | distance maximale, en pixels écran, entre le curseur et le point accroché |
| Profondeur | « point accroché » (3D réel) ; « même profondeur que le 1er sommet » (contour plan, par exemple le fond d'un tableau de fenêtre) ; « profondeur fixe » (valeur saisie, en m, négative = en retrait) |
| Ortho | chaque segment est horizontal ou vertical dans le plan de la façade |
| Accrocher aux sommets déjà saisis | un clic près d'un sommet existant le reprend exactement (contours jointifs) |

« Exporter la coupe (LAZ) » écrit les points de la tranche quand elle est active. **Nuage complet** revient à l'affichage normal.

## Tests

Les tests n'ont pas besoin d'écran :

```bash
python tests/test_core.py      # ou : python -m pytest tests
```

Ils couvrent la lecture LAZ, les coupes, la détection des 4 façades du nuage de démonstration, la cohérence des coordonnées 3D, la digitalisation, les allers-retours DXF et GeoJSON, les conversions SCU, les vues du cube de navigation le relief des façades (bande de profondeur, carte de relief, saisie à une profondeur) et le dessin dans la tranche 3D (accrochage au point visé, contraintes de profondeur et ortho, calques DXF). Le rendu 3D et la fenêtre Qt sont aussi testés quand un contexte OpenGL est disponible (sinon ignorés). Ils tournent sur Windows, Linux et macOS via GitHub Actions.

## Organisation du code

| Fichier | Rôle |
|---|---|
| `app.py` | lance l'application graphique |
| `lidar_app/core.py` | lecture LAS/LAZ, coupes, détection des façades (RANSAC), repère u/v, GeoJSON |
| `lidar_app/dxf_io.py` | écriture / relecture DXF |
| `lidar_app/viewer.py` | scène 3D PyVista (`LidarScene`) et visionneuse autonome |
| `lidar_app/main_window.py` | fenêtre principale Qt |
| `lidar_app/digitize.py` | fenêtre de digitalisation 2D (façade ou coupe dans le SCU), réglages de relief |
| `lidar_app/relief.py` | bande de profondeur autour d'une façade, carte de relief, ombrage, coupe, orthoimage PNG + calage |
| `lidar_app/ucs.py` | SCU (repère utilisateur), coupes et plans de travail dans le SCU |
| `lidar_app/navcube.py` | cube de navigation cliquable |
| `lidar_app/slice3d.py` | tranche 3D d'une façade, accrochage d'un clic au nuage, saisie de polylignes 3D |
| `demo_data.py` | générateur de nuage synthétique |
| `packaging/` | icône, gel PyInstaller, scripts des installateurs Windows / macOS / Linux |
| `tests/test_core.py` | tests |

## Pistes

- export Shapefile ;
- signature des installateurs (Windows, Apple) ;
- propagation du CRS dans le DXF.
