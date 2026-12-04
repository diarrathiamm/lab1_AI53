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

## Étape 6 — Prévoir les recalculs DVC

Hypothèse : tous les résultats sont déjà à jour, les changements sont étudiés séparément et le Run sélectionné reste le même.

| Changement | VALIDATE | PREPARE | TRAIN | EVALUATE |
|---|---|---|---|---|
| `train.learning_rate` change | REUSED | REUSED | RERUN | REUSED |
| `data.image_size` change | REUSED | RERUN | RERUN | NEEDS UPDATE |
| Commentaire ajouté dans `src/validate_data.py`, rapport identique | RERUN | REUSED | REUSED | REUSED |
| `README.md` modifié seul | REUSED | REUSED | REUSED | REUSED |

Changer `train.learning_rate` modifie un paramètre déclaré pour TRAIN : TRAIN se relance. Les entrées de VALIDATE et PREPARE ne changent pas. Le Run sélectionné reste fixe, donc EVALUATE conserve ses entrées.

Modifier `src/validate_data.py` change une dépendance de VALIDATE, qui se relance. Si le rapport qualité produit reste identique, PREPARE reçoit la même entrée ; TRAIN et EVALUATE conservent aussi leurs entrées.

### Choix avant les expériences

La métrique principale pour choisir le modèle sera la macro-F1 de validation au dernier epoch : elle donne la même importance aux trois classes. En cas d'égalité, je comparerai l'accuracy de validation, puis la durée d'entraînement.

Je prévois qu'abaisser le taux d'apprentissage de 0,001 à 0,0003 rendra les mises à jour des poids plus petites. Avec seulement quatre epochs, cela pourrait ralentir la convergence et diminuer le score final.

### Vérifications observées

| Exécution | VALIDATE | PREPARE | TRAIN | EVALUATE |
|---|---|---|---|---|
| Run A initial | RERUN | RERUN | RERUN | NOT RUN |
| Relance sans changement | REUSED | REUSED | REUSED | NOT RUN |
| Commentaire dans le validateur | RERUN | REUSED | REUSED | NOT RUN |
| Run B : `train.learning_rate=0.0003` | REUSED | REUSED | RERUN | NOT RUN |

Le Run A a pour identifiant MLflow `808b55333f844f9b9e4e7e0bd245cf91`. Au dernier epoch : accuracy de validation = 0,6466 ; macro-F1 de validation = 0,6321 ; durée d'entraînement = 99,32 s. Le test avec le commentaire confirme la prévision : le rapport qualité n'a pas changé, donc la préparation et l'entraînement ont été réutilisés.

Le Run B (`2bd3adf9671247328a9dc78a75a32368`) a utilisé `learning_rate=0.0003`. Au dernier epoch, son accuracy de validation est 0,6165, sa macro-F1 est 0,6091 et sa durée d'entraînement est 119,27 s. DVC a réutilisé VALIDATE et PREPARE et relancé uniquement TRAIN, conformément à la prévision. Par rapport au Run A (macro-F1 = 0,6321), ce résultat est compatible avec une convergence plus lente en quatre epochs ; un seul essai ne suffit pas à conclure que ce taux est toujours moins bon.

## Étape 7 — Comparer trois expériences contrôlées

Pour le Run C, je reprends les paramètres du Run A et augmente uniquement le dropout de 0,30 à 0,50. Je prévois que cette régularisation réduira le surapprentissage, mais qu'elle pourrait aussi ralentir l'apprentissage en seulement quatre epochs.

| Run | Changement par rapport à A | Accuracy validation | Macro-F1 validation | Durée | Run ID MLflow |
|---|---|---:|---:|---:|---|
| A | Référence | 0,6466 | 0,6321 | 99,32 s | `808b55333f844f9b9e4e7e0bd245cf91` |
| B | Taux d'apprentissage : 0,0003 | 0,6165 | 0,6091 | 119,27 s | `2bd3adf9671247328a9dc78a75a32368` |
| C | Dropout : 0,50 | 0,6165 | 0,6068 | 139,21 s | `d6268a848dce41bdadb0fad70f0bd85d` |

B obtient un score final inférieur à A, ce qui va dans le sens de la prévision d'une convergence plus lente avec un taux d'apprentissage réduit. C obtient aussi un score final inférieur à A : l'augmentation du dropout n'a pas amélioré le modèle enregistré au dernier epoch. Même si la macro-F1 de C atteignait 0,6511 au troisième epoch, le modèle sauvegardé est celui du quatrième. Ces comparaisons reposent sur une seule graine et 133 images de validation ; de petits écarts ne prouvent pas qu'un réglage est meilleur en général.

### Question 6

Je choisis la macro-F1 comme métrique principale parce qu'elle donne le même poids aux trois classes. Je réserve le jeu de test pour une seule évaluation après le choix du modèle, afin qu'il ne serve pas à sélectionner ou ajuster les candidats.

## Étape 8 — Sélection et test final

Je sélectionne le Run A (`808b55333f844f9b9e4e7e0bd245cf91`) avant de consulter le jeu de test. Sa macro-F1 de validation au dernier epoch est la meilleure des trois : 0,6321 ; son accuracy est de 0,6466. Il est également le plus rapide des trois essais (99,32 s). Limite : la comparaison utilise une seule graine et seulement 133 images de validation ; le classement pourrait varier sur un autre échantillon.

Le test final du Run A a été effectué après sa sélection. Le fichier `reports/test_metrics.json` confirme le Run ID `808b55333f844f9b9e4e7e0bd245cf91`. Sur les 128 images de test, l'accuracy est de 0,6484 (64,84 %) et la macro-F1 de 0,6445.