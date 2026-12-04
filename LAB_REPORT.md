# AI53 — Compte rendu du laboratoire

## Étape 0 — Audit du projet de départ

| Fichier ou réglage | Problème constaté | Correction prévue |
|---|---|---|
| `src/reproducibility.py` | Les graines NumPy et PyTorch ne sont pas définies. | Compléter `set_reproducibility()`. |
| `src/reproducibility.py` | Les graines des workers et du générateur DataLoader sont incomplètes. | Compléter `seed_worker()` et `make_generator()`. |
| `src/validate_data.py` | La validation des données n’est pas implémentée. | Vérifier les dossiers, les classes, les quantités et la lecture des images. |
| `src/provenance.py` | Le manifeste décrivant un entraînement n’est pas construit. | Enregistrer le code, les données, les versions et les paramètres utilisés. |
| `src/train.py` | Les paramètres, les métriques et le modèle ne sont pas enregistrés dans MLflow. | Compléter les blocs TODO de l’entraînement. |
| `dvc.yaml` | Le fichier qui définit le pipeline DVC n’existe pas encore. | Créer les étapes du pipeline à l’étape 4. |

### Question 1

Un fichier `model.pt` fonctionnel ne suffit pas à reproduire une expérience. Il ne précise pas à lui seul quelles versions du code et des données, quels paramètres et quels logiciels ont servi à entraîner le modèle.

## Étape 1 — Rendre l’entraînement répétable

`pyproject.toml` décrit les dépendances du projet. `uv.lock` fixe les versions à installer. `.venv/` contient l’environnement Python installé sur cet ordinateur.

Les graines de Python, NumPy et PyTorch sont maintenant fixées. Le générateur du DataLoader contrôle l’ordre de mélange des données ; les workers reçoivent aussi une graine.

### Question 2

`random_state=42` ne garantit pas des résultats identiques bit à bit sur tous les ordinateurs. Le matériel, les versions des logiciels et certaines opérations GPU peuvent produire des différences.

## Étape 2 — Versionner les images

Les trois archives ont passé la vérification SHA-256. Le jeu extrait contient 1 034 images d’entraînement, 133 de validation et 128 de test.

### Question 3

Le dépôt Git distant conserve le code, la configuration et le fichier `data/raw.dvc`, qui désigne la version des images. Le stockage DVC distant conserve les images elles-mêmes. `git push` ne transfère pas les images gérées par DVC : il faut aussi exécuter `dvc push`.

## Étape 3 — Contrôle qualité des données

Le validateur vérifie les trois ensembles, les trois classes, leurs effectifs et le décodage complet de chaque image. Les fichiers de métadonnées sans extension d’image ne sont pas comptés. Résultat sur les données du projet : PASS, 1 295 images.

## Étape 4 — Pipeline DVC

Le pipeline contient quatre étapes : `validate`, `prepare`, `train` et `evaluate`.

`prepare` dépend du rapport qualité pour ne traiter que des données validées. Il dépend aussi directement de `data/raw` : si les images brutes changent, la préparation doit être refaite.

Une modification des paramètres d'entraînement, comme `train.learning_rate`, doit relancer `train`, sans relancer la validation ni la préparation. `evaluate` suit `selection.run_id` afin que le résultat du test corresponde toujours au modèle sélectionné. Les scores du test sont suivis comme métriques dans `reports/test_metrics.json`.

## Étape 5 — Traçabilité des entraînements

Chaque entraînement crée un Run MLflow. Son manifeste indique le commit Git, l'identité des données d'entraînement et de validation, les versions logicielles, les paramètres et le Run ID.

### Question 4

Git conserve l'historique du code et de la configuration. DVC suit les versions des données et les dépendances du pipeline. MLflow enregistre, pour chaque entraînement, les paramètres, les métriques, les rapports et le modèle.