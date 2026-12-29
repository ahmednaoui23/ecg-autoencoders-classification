# Classification de signaux ECG par autoencodeurs et Machine Learning

Deux méthodes d'apprentissage de représentations, l'autoencodeur (AE) et l'autoencodeur variationnel (VAE), suivies de trois classifieurs (SVM, Random Forest, régression logistique), sur les bases MIT-BIH et PTB-XL.

Le notebook `Projet_ECG_AE_VAE.ipynb` contient le code, les résultats et les interprétations. Ce document en donne le guide de lecture.

## Sommaire

1. Vue d'ensemble
2. Autoencodeurs
3. Protocole expérimental
4. Organisation du notebook
5. Résultats MIT-BIH
6. Résultats PTB-XL
7. Discussion
8. Exécution

## 1. Vue d'ensemble

![Chaîne de traitement](diagrammes/01_chaine_traitement.png)

## 2. Autoencodeurs

### Autoencodeur classique

![Architecture de l'AE](diagrammes/02_architecture_ae.png)

L'encodeur résume un battement (234 points pour MIT-BIH, 65 pour PTB-XL) en un petit vecteur z ; le décodeur reconstruit le signal à partir de z. Aucune étiquette n'est utilisée.

### Autoencodeur variationnel

![Architecture du VAE](diagrammes/03_architecture_vae.png)

L'encodeur décrit chaque battement par une distribution (moyenne et variance). La divergence KL rapproche ces distributions d'une loi normale centrée réduite, au prix d'une reconstruction moins précise.

## 3. Protocole expérimental

![Protocole](diagrammes/04_protocole.png)

## 4. Organisation du notebook

| Section | Contenu |
|---|---|
| 0 | GPU, paramètres, cache et reprise |
| 1 | Chargement, filtrage, extraction des battements |
| 2 | Exploration et découpage par patient |
| 3 | Définition de l'AE et du VAE, entraînement |
| 4 | Classifieurs et métriques |
| 5 | Influence du prétraitement |
| 6 | Hyperparamètres et dimension latente |
| 7 | Réglage des classifieurs sur la validation |
| 8 et 9 | Évaluation finale sur le test |
| Partie A (A.1 à A.8) | Exécution sur MIT-BIH, avec interprétations |
| Partie B (B.1 à B.8) | Exécution sur PTB-XL, avec interprétations |
| Fin | Tableau bilan et discussion |

## 5. Résultats MIT-BIH

### Signaux et annotations

*Lecture : Signal brut et signal filtré ; chaque point rouge est un battement avec son étiquette.*

![Signaux et annotations](resultats/MIT-BIH/01_signaux_annotations.png)

**Interprétation.**
- Sur les exemples, le filtrage ramène la ligne de base autour de zéro sans déplacer les pics. L'enregistrement 208 montre des battements V et F, plus larges ou de forme différente des battements N.
- En moyenne, **S ressemble beaucoup à N** : ce qui les distingue est surtout le moment où le battement survient, information absente d'une fenêtre isolée. **V** est large et très variable d'un battement à l'autre.
- Le déséquilibre est très fort : N = 89,3 %, F = 0,8 % (rapport 113:1). Seuls 16 patients sur 45 présentent des battements F.
- Les enregistrements 102 et 104 n'ont pas la dérivation MLII et sont exclus. Les battements hors des quatre classes N, S, V, F (stimulés, non classifiables) ne sont pas utilisés.

### Battement moyen par classe

*Lecture : La courbe est la moyenne, la zone claire l'écart-type autour d'elle.*

![Battement moyen par classe](resultats/MIT-BIH/02_battement_moyen.png)

**Interprétation.** V se distingue par un complexe large et très variable. S a une forme proche de N, ce qui annonce des confusions entre ces deux classes.

### Répartition des classes

*Lecture : Nombre de battements par classe, en échelle logarithmique : un même écart vertical correspond à un même rapport.*

![Répartition des classes](resultats/MIT-BIH/03_distribution.png)

**Interprétation.** N domine très largement. F est environ cent fois plus rare : l'accuracy seule serait trompeuse.

### Courbes d'apprentissage et de validation

*Lecture : Perte à chaque époque. Une courbe de validation loin au-dessus de celle du train signale une généralisation difficile.*

![Courbes d'apprentissage et de validation](resultats/MIT-BIH/04_courbes_apprentissage.png)

**Interprétation.**
- **Dimension latente :** pour l'AE, la MSE de validation chute quand la dimension augmente (0,059 → 0,016 → 0,0037). Pour le VAE, elle change peu (0,063 → 0,055 → 0,058) : la pénalité KL limite l'information transmise par l'espace latent, quelle que soit sa taille.
- **β :** un β plus grand diminue la KL et dégrade la reconstruction. β = 0,5 donne le meilleur macro-F1 de validation.
- **Courbes :** l'écart entre train et validation est net, surtout en dimension 8. La validation porte sur d'autres patients, dont la morphologie diffère. L'arrêt anticipé conserve le meilleur modèle. L'AE de dimension 32 atteint la limite de 300 époques en progressant encore très lentement.

### Influence de la dimension latente

*Lecture : Macro-F1 de validation selon la dimension, pour chaque classifieur.*

![Influence de la dimension latente](resultats/MIT-BIH/05_influence_dimension.png)

**Interprétation.**
- La dimension la plus grande n'est pas la meilleure pour classer : la dimension **8 pour l'AE** et **16 pour le VAE** sont retenues. Mieux reconstruire ne signifie pas mieux discriminer.
- Les hyperparamètres des classifieurs ont un effet limité : en moyenne 0,004 de macro-F1 pour la régression logistique, 0,021 pour Random Forest et 0,039 pour le SVM, le plus sensible.
- Les écarts entre dimensions ne sont pas réguliers : avec 7 patients de validation, une différence de quelques centièmes n'est pas significative.

### Signaux originaux et reconstruits

*Lecture : Un battement de test par classe : original et sortie du décodeur.*

![Signaux originaux et reconstruits](resultats/MIT-BIH/06_reconstructions.png)

**Interprétation.** La forme générale et le pic R sont restitués ; les petites ondes sont lissées ou parfois déformées.

### Comparaison des espaces latents

*Lecture : Projection en deux dimensions (ACP et t-SNE) ; une couleur par classe.*

![Comparaison des espaces latents](resultats/MIT-BIH/07_espace_latent.png)

**Interprétation.**
- Les deux modèles reproduisent le pic R et la forme générale. Les détails de faible amplitude sont lissés ou parfois déformés (classes V et F pour l'AE).
- Les MSE de test (AE 0,073, VAE 0,069) **ne sont pas comparables directement**, car les dimensions retenues diffèrent (8 et 16). À dimension égale, en validation, l'AE reconstruit nettement mieux (0,016 contre 0,055 en dimension 16).
- La classe **S** est la moins bien reconstruite. La moyenne de la MSE est bien plus élevée que la médiane : quelques battements sont très mal reconstruits.
- **Espace latent :** la t-SNE montre de nombreux îlots qui ne correspondent pas aux classes, vraisemblablement liés aux patients. Une partie des V est bien isolée, S se mélange à N et F n'est pas visible. Les silhouettes proches de zéro (AE −0,03, VAE 0,04) confirment la faible séparation.

### Comparaison sur le test

*Lecture : Accuracy, macro-F1 et AUC des six combinaisons.*

![Comparaison sur le test](resultats/MIT-BIH/08_comparaison_test.png)

**Interprétation.** La régression logistique est la plus faible. Une accuracy élevée (VAE + SVM) ne donne pas le meilleur macro-F1, car S et F y sont presque ignorés.

### Matrices de confusion

*Lecture : Lignes : classe réelle. Colonnes : classe prédite. La diagonale contient les bonnes réponses.*

![Matrices de confusion](resultats/MIT-BIH/09_matrices_confusion.png)

**Interprétation.**
- **Meilleur couple selon la validation : VAE + Random Forest** (test : accuracy 0,780, macro-F1 0,423, AUC 0,828). AE + SVM a un macro-F1 très proche (0,420) : on ne peut pas affirmer qu'un des deux est meilleur.
- **Accuracy :** tous les modèles sont sous les 0,906 obtenus en répondant toujours « N », mais cette réponse ne détecte aucune anomalie (macro-F1 0,238). Le macro-F1 est donc la mesure pertinente.
- **Par classe :** V est bien détecté (rappel 0,87) mais avec beaucoup de fausses alarmes (précision 0,27) : 2 517 battements N sont prédits V. S est moyen (F1 0,40). F échoue (2 battements sur 12).
- **ROC :** V est la classe la plus séparable (AUC 0,85 à 0,96). Pour S, l'AUC varie fortement selon le classifieur, parfois sous 0,5 : la frontière apprise ne se transfère pas aux nouveaux patients. La courbe F, en escalier, repose sur 12 battements.
- **Variabilité entre patients :** accuracy médiane 0,90 mais minimum 0,01. Sur certains patients, le modèle échoue presque totalement.
- La **régression logistique** est la plus faible : les classes ne sont pas séparables linéairement dans l'espace latent.

### Courbes ROC et AUC

*Lecture : Une courbe par classe contre toutes les autres. Plus elle monte vers le coin supérieur gauche, mieux c'est ; la diagonale correspond au hasard.*

![Courbes ROC et AUC](resultats/MIT-BIH/10_roc_auc.png)

**Interprétation.** V est la classe la mieux séparée. Les courbes de S sont instables d'un classifieur à l'autre ; celles de F, en escalier, reposent sur 12 battements seulement.

### Résultats sur le test

| Représentation | Classifieur | Accuracy | Précision | Rappel | Macro-F1 | AUC |
|---|---|---|---|---|---|---|
| AE | LogReg | 0.494 | 0.318 | 0.326 | 0.274 | 0.609 |
| AE | SVM | 0.821 | 0.410 | 0.496 | 0.420 | 0.820 |
| AE | RandomForest | 0.823 | 0.440 | 0.469 | 0.413 | 0.828 |
| VAE | LogReg | 0.591 | 0.325 | 0.473 | 0.309 | 0.749 |
| VAE | SVM | 0.854 | 0.357 | 0.442 | 0.383 | 0.737 |
| VAE | RandomForest | 0.780 | 0.402 | 0.566 | 0.423 | 0.828 |

### Influence du déséquilibre

**Interprétation.** Sans pondération, l'accuracy est élevée mais les classes rares sont presque ignorées (rappel S ≤ 0,015, rappel F ≤ 0,025). La pondération augmente le macro-F1 des trois classifieurs, surtout grâce à V (Random Forest : rappel V 0,57 → 0,87) et un peu à S. Elle **atténue le déséquilibre sans le résoudre** : F reste sous 0,10 de rappel, avec très peu de patients pour apprendre.

### Influence du prétraitement

**Interprétation.** Le filtrage avec z-score par battement donne le meilleur macro-F1 de validation (0,410), devant le signal brut (0,387) et le filtrage avec normalisation du train (0,382). Une explication plausible : normaliser chaque battement réduit les différences d'amplitude entre patients. Les écarts restent faibles (moins de 0,03) sur une validation de 7 patients : ils ne permettent pas de conclure fortement.

## 6. Résultats PTB-XL

### Signaux et annotations

*Lecture : Signal brut et signal filtré ; chaque point rouge est un battement avec son étiquette.*

![Signaux et annotations](resultats/PTB-XL/01_signaux_annotations.png)

**Interprétation.**
- L'exemple MI montre une forte dérive de la ligne de base, que le filtrage supprime.
- **Détection des pics R :** vérifiée à part sur MIT-BIH ramené à 100 Hz (tolérance ±100 ms), elle retrouve 96,7 % des battements annotés et 99,4 % de ses détections sont correctes.
- Les battements moyens des classes sont proches, sauf **CD** (troubles de conduction), beaucoup plus variable.
- Déséquilibre : NORM = 54 %, HYP = 3,3 % (rapport 16:1), moins extrême que sur MIT-BIH.
- **Approximation assumée :** le diagnostic concerne l'enregistrement entier. Chaque battement en hérite, même s'il a l'air normal. Seuls les 16 272 enregistrements à une seule superclasse sont gardés, et une seule dérivation (II) est utilisée.

### Battement moyen par classe

*Lecture : La courbe est la moyenne, la zone claire l'écart-type autour d'elle.*

![Battement moyen par classe](resultats/PTB-XL/02_battement_moyen.png)

**Interprétation.** Les moyennes se ressemblent beaucoup, sauf CD, plus variable. La séparation des classes s'annonce difficile.

### Répartition des classes

*Lecture : Nombre de battements par classe, en échelle logarithmique : un même écart vertical correspond à un même rapport.*

![Répartition des classes](resultats/PTB-XL/03_distribution.png)

**Interprétation.** NORM représente un peu plus de la moitié des battements ; HYP est la classe la plus rare.

### Courbes d'apprentissage et de validation

*Lecture : Perte à chaque époque. Une courbe de validation loin au-dessus de celle du train signale une généralisation difficile.*

![Courbes d'apprentissage et de validation](resultats/PTB-XL/04_courbes_apprentissage.png)

**Interprétation.**
- **AE :** la MSE de validation diminue avec la dimension (0,028 → 0,0079 → 0,0023). La fenêtre ne compte que 65 points, donc une dimension de 32 ne compresse que d'un facteur 2.
- **VAE :** la MSE plafonne à partir de la dimension 16 (0,0139 puis 0,0133), à cause de la pénalité KL.
- **β = 0,1** est retenu : meilleure reconstruction et meilleur macro-F1.
- **Courbes :** train et validation restent proches, donc peu de surapprentissage. Pour le VAE, la perte de validation est sous celle du train car l'entraînement ajoute un bruit aléatoire à z, alors que la validation utilise la moyenne μ.

### Influence de la dimension latente

*Lecture : Macro-F1 de validation selon la dimension, pour chaque classifieur.*

![Influence de la dimension latente](resultats/PTB-XL/05_influence_dimension.png)

**Interprétation.** Le gain le plus net se produit entre les dimensions 8 et 16. Au-delà, les scores bougent peu. La dimension **16** est retenue pour l'AE et **32** pour le VAE. Les hyperparamètres des classifieurs ont très peu d'effet (au plus 0,012 en moyenne). Random Forest est le meilleur sur les représentations des deux autoencodeurs.

### Signaux originaux et reconstruits

*Lecture : Un battement de test par classe : original et sortie du décodeur.*

![Signaux originaux et reconstruits](resultats/PTB-XL/06_reconstructions.png)

**Interprétation.** Les courbes reconstruites se superposent presque aux originales.

### Comparaison des espaces latents

*Lecture : Projection en deux dimensions (ACP et t-SNE) ; une couleur par classe.*

![Comparaison des espaces latents](resultats/PTB-XL/07_espace_latent.png)

**Interprétation.**
- Les reconstructions se superposent presque aux originaux. **CD** est la classe la moins bien reconstruite, en accord avec sa forte variabilité.
- L'AE (dimension 16) reconstruit mieux que le VAE (dimension 32), alors qu'il dispose d'un espace latent plus petit.
- **Une bonne reconstruction ne suffit pas :** les classes se recouvrent largement en ACP et en t-SNE (silhouettes proches de 0,01). Certains CD et MI forment des groupes un peu à part. L'autoencodeur apprend à reproduire le signal, pas à séparer des diagnostics.

### Comparaison sur le test

*Lecture : Accuracy, macro-F1 et AUC des six combinaisons.*

![Comparaison sur le test](resultats/PTB-XL/08_comparaison_test.png)

**Interprétation.** Random Forest arrive en tête pour les deux représentations, et l'écart entre AE et VAE est faible.

### Matrices de confusion

*Lecture : Lignes : classe réelle. Colonnes : classe prédite. La diagonale contient les bonnes réponses.*

![Matrices de confusion](resultats/PTB-XL/09_matrices_confusion.png)

**Interprétation.**
- **Meilleur couple selon la validation : AE + Random Forest** (test : accuracy 0,676, macro-F1 0,529, AUC 0,823). VAE + Random Forest est équivalent (0,525 et 0,832).
- Répondre toujours « NORM » donnerait 0,543 d'accuracy et 0,141 de macro-F1 : les modèles apprennent une information réelle.
- **Par classe :** NORM (F1 0,79), CD (0,66), STTC (0,59), MI (0,47), **HYP (0,14)**. HYP est rare, et son diagnostic repose habituellement sur les amplitudes de plusieurs dérivations, alors qu'une seule est utilisée ici.
- **MI** est souvent confondu avec NORM et STTC. L'infarctus peut n'être visible que dans certaines dérivations.
- **ROC :** CD a la meilleure AUC (jusqu'à 0,92), HYP la plus faible (0,62 à 0,70).
- L'accuracy par patient est soit très bonne soit nulle pour certains (médiane 0,92, minimum 0) : les battements d'un même enregistrement ont des formes proches et reçoivent souvent la même prédiction.

### Courbes ROC et AUC

*Lecture : Une courbe par classe contre toutes les autres. Plus elle monte vers le coin supérieur gauche, mieux c'est ; la diagonale correspond au hasard.*

![Courbes ROC et AUC](resultats/PTB-XL/10_roc_auc.png)

**Interprétation.** CD est la classe la mieux séparée et HYP la moins bien, pour les six combinaisons.

### Résultats sur le test

| Représentation | Classifieur | Accuracy | Précision | Rappel | Macro-F1 | AUC |
|---|---|---|---|---|---|---|
| AE | LogReg | 0.530 | 0.466 | 0.522 | 0.462 | 0.789 |
| AE | SVM | 0.608 | 0.503 | 0.554 | 0.511 | 0.804 |
| AE | RandomForest | 0.676 | 0.537 | 0.534 | 0.529 | 0.823 |
| VAE | LogReg | 0.555 | 0.474 | 0.543 | 0.478 | 0.802 |
| VAE | SVM | 0.608 | 0.489 | 0.545 | 0.503 | 0.798 |
| VAE | RandomForest | 0.681 | 0.535 | 0.533 | 0.525 | 0.832 |

### Influence du déséquilibre

**Interprétation.** Sans pondération, **HYP n'est presque jamais prédit** (rappel inférieur à 0,01) et NORM est favorisé (rappel supérieur à 0,91). La pondération améliore le macro-F1 et le rappel de MI, STTC, CD et HYP, au prix de NORM et de l'accuracy. L'effet sur HYP dépend du classifieur : 0,51 avec la régression logistique, 0,08 seulement avec Random Forest.

### Influence du prétraitement

**Interprétation.** Ici le meilleur choix est le filtrage avec **normalisation ajustée sur le train** (0,474), devant le brut (0,465) et le z-score par battement (0,446). Cette normalisation conserve l'amplitude, une information utile au diagnostic (par exemple pour l'hypertrophie). Le meilleur prétraitement dépend donc de la base et de la tâche.

## 7. Discussion

**AE contre VAE.** À dimension égale, l'AE reconstruit nettement mieux, car le VAE paie une pénalité KL qui régularise son espace latent. Pour la classification, les deux sont **très proches** : aucun ne domine sur les deux bases avec tous les classifieurs.

**Les trois classifieurs.** Random Forest est le meilleur ou parmi les meilleurs ; le SVM est proche mais plus sensible à ses hyperparamètres (et n'apprend ici que sur 10 000 battements) ; la régression logistique est généralement la moins bonne, ce qui indique des frontières non linéaires.

**Influences étudiées.**
- *Dimension latente :* elle améliore la reconstruction de l'AE, mais pas forcément la classification.
- *Hyperparamètres :* effet limité sur les classifieurs ; β règle le compromis reconstruction / régularisation du VAE.
- *Prétraitement :* le meilleur choix diffère entre les deux bases.
- *Déséquilibre :* la pondération aide, sans résoudre le cas des classes très rares.

**MIT-BIH et PTB-XL.** Les scores des deux bases **ne se comparent pas directement** : les classes, les étiquettes (battement ou enregistrement) et le nombre de patients sont différents.

**Limites.**
- Pics R de PTB-XL détectés automatiquement et diagnostic hérité par chaque battement.
- Une seule dérivation par base.
- Aucune information de rythme (intervalle entre battements), pourtant utile pour la classe S.
- Très peu de battements F en validation et en test sur MIT-BIH.
- Un seul découpage et une seule initialisation : les petits écarts ne sont pas significatifs.
- La durée maximale d'entraînement a été augmentée après une première exécution dont les résultats de test avaient été affichés ; la raison était l'arrêt des autoencodeurs à la limite d'époques.

**Pistes d'amélioration.** Ajouter les intervalles RR, utiliser les 12 dérivations de PTB-XL, essayer des autoencodeurs convolutifs et répéter les expériences sur plusieurs découpages.

**Conclusion.** Les représentations apprises sans étiquettes conservent bien la forme des battements et permettent de détecter certaines anomalies (V sur MIT-BIH, CD sur PTB-XL) chez des patients jamais vus. Elles restent insuffisantes pour les classes rares ou définies par le rythme ou par plusieurs dérivations.

## 8. Exécution

Dans PowerShell, depuis ce dossier :

    & "$HOME\ecg_env\Scripts\jupyter.exe" lab Projet_ECG_AE_VAE.ipynb

Choisir le noyau « ECG (GPU) », puis Run, Run All Cells.

- Données attendues : `../datasets/mitbih` et `../datasets/ptbxl`.
- Cache : `%USERPROFILE%\ecg_cache`. Le supprimer force le recalcul complet.
- Après un arrêt, relancer l'exécution : les calculs terminés sont relus et un entraînement interrompu reprend à la dernière époque enregistrée.
- Figures et tableaux : dossier `resultats/`. Schémas : dossier `diagrammes/`.

Les interprétations correspondent à l'exécution livrée ; si un paramètre change, elles sont à revérifier.

Pour lire ce document mis en forme : dans VS Code, Ctrl+Shift+V ; dans JupyterLab, clic droit sur le fichier, Open With, Markdown Preview.

## Données

Les bases ne sont pas incluses dans ce dépôt.

- MIT-BIH Arrhythmia Database : https://physionet.org/content/mitdb/1.0.0/
- PTB-XL : https://physionet.org/content/ptb-xl/
