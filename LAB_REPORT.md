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