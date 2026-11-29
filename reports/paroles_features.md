# Paroles et recommandation

## Corpus et contrôles

Sur 8,249,131 morceaux du catalogue, 1,993,057 ont un extrait non vide (24.16 %). Les statistiques suivantes portent sur les identifiants distincts utilisés pour cette validation (visibles, candidats, repli et échantillon d’apprentissage). La clé song_id est conservée comme track_id. Les extraits sont tronqués à 500 caractères.

| morceaux | absents | courts | exploitables | texte_dupliqué | parasites | balises | mood_incertain_exploitable |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 876333 | 570865 | 1033 | 304435 | 115744 | 9 | 2882 | 276299 |

Dans ce périmètre, 34.74 % des morceaux ont au moins huit mots nettoyés. Une empreinte identique signale un texte nettoyé répété dans ce périmètre. Les titres musicaux restent distincts pour recommander. Les extraits de moins de huit mots sont neutres. Une absence de texte ne renseigne pas sur le caractère instrumental.

## Langues, thèmes et émotions

| langue | morceaux | part_pct | indice_moyen |
| --- | --- | --- | --- |
| en | 156037 | 51,25 | 0,957 |
| pt | 39612 | 13,01 | 0,69 |
| es | 36728 | 12,06 | 0,654 |
| fr | 33160 | 10,89 | 0,804 |
| inconnue | 20317 | 6,67 | 0,109 |
| de | 9198 | 3,02 | 0,826 |
| it | 3808 | 1,25 | 0,637 |
| nl | 2181 | 0,72 | 0,697 |
| ru | 1770 | 0,58 | 0,98 |
| multilingue | 1624 | 0,53 | 0,658 |

L’indice de langue mesure la marge entre deux votes lexicaux, sans calibration probabiliste. Huit lexiques sont disponibles. Des fenêtres de douze mots permettent de repérer deux langues. Les thèmes et émotions peuvent se cumuler. Les scores comptent les expressions pour 100 mots avec répétitions amorties. Pour une négation proche, on retire l’indice plutôt que de lui attribuer l’émotion opposée. Les indices de mood reposent sur un lexique distinct de celui des sujets.

| Dimension | Morceaux avec indice | Score moyen |
| --- | --- | --- |
| amour | 82410 | 0,452 |
| solitude | 28974 | 0,121 |
| spiritualité | 20623 | 0,096 |
| nostalgie | 18853 | 0,078 |
| tristesse | 17009 | 0,071 |
| espoir | 14737 | 0,058 |
| fête | 11006 | 0,049 |
| vie quotidienne | 7333 | 0,029 |
| rupture | 6491 | 0,026 |
| colère | 6210 | 0,024 |
| révolte | 1069 | 0,004 |

| Dimension | Morceaux avec indice | Score moyen |
| --- | --- | --- |
| romantique | 14961 | 0,067 |
| joyeux | 13760 | 0,057 |
| triste | 8089 | 0,032 |
| mélancolique | 5198 | 0,021 |
| apaisé | 2532 | 0,01 |
| festif | 1611 | 0,007 |
| en colère | 1092 | 0,004 |
| plein d’espoir | 480 | 0,002 |

## Profils appris sans genre annoté

TF-IDF sur mots et bigrammes, puis analyse sémantique latente (LSA, 32 axes) et huit groupes par K-means. Ajustement sur 11833 extraits distincts de morceaux vus hors validation (graine 2026). Les 3 groupes locaux par langue combinent LSA, thèmes, moods, diversité et répétition. Les noms ci-dessous résument les dimensions les plus marquées, même si leur niveau absolu est faible.

En pondérant les groupes par leur taille, 92.7 % des morceaux ont la langue majoritaire de leur groupe. À titre de comparaison, la catégorie la plus fréquente du corpus exploitable est en (51.3 %). Les groupes intra-langue permettent d’examiner les différences d’écriture que masque cette concentration.

La description mentionne un thème à partir de 0,3 indice pour 100 mots en moyenne et des lignes souvent répétées à partir de 20 % de lignes dupliquées. Le découpage en lignes dépend de la mise en forme des extraits.

| Groupe | Description | Morceaux | Langue majoritaire | Part majoritaire | Thème le plus marqué | Mood le plus marqué | Diversité | Lignes répétées |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | en · peu d’indices thématiques · peu de lignes répétées | 38894 | en | 0,991 | amour | joyeux | 0,599 | 0,155 |
| 1 | fr · peu d’indices thématiques · peu de lignes répétées | 33806 | fr | 0,967 | amour | romantique | 0,636 | 0,132 |
| 2 | es · amour · peu de lignes répétées | 39392 | es | 0,927 | amour | romantique | 0,621 | 0,134 |
| 3 | pt · amour · peu de lignes répétées | 41874 | pt | 0,932 | amour | romantique | 0,615 | 0,162 |
| 4 | en · amour · peu de lignes répétées | 60406 | en | 0,992 | amour | romantique | 0,549 | 0,193 |
| 5 | de · peu d’indices thématiques · peu de lignes répétées | 9301 | de | 0,947 | amour | joyeux | 0,673 | 0,146 |
| 6 | inconnue · peu d’indices thématiques · lignes souvent répétées | 26624 | inconnue | 0,485 | amour | joyeux | 0,589 | 0,208 |
| 7 | en · amour · peu de lignes répétées | 52567 | en | 0,997 | amour | romantique | 0,565 | 0,154 |

| Groupe | Description | Morceaux | Langue majoritaire | Part majoritaire | Thème le plus marqué | Mood le plus marqué | Diversité | Lignes répétées |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | en · solitude · peu de lignes répétées | 10820 | en | 1 | solitude | triste | 0,587 | 0,132 |
| 1 | en · peu d’indices thématiques · peu de lignes répétées | 103618 | en | 1 | spiritualité | joyeux | 0,568 | 0,179 |
| 2 | en · amour · peu de lignes répétées | 41595 | en | 1 | amour | romantique | 0,562 | 0,16 |
| 3 | fr · peu d’indices thématiques · peu de lignes répétées | 27733 | fr | 1 | solitude | joyeux | 0,636 | 0,133 |
| 4 | fr · amour · peu de lignes répétées | 3981 | fr | 1 | amour | joyeux | 0,641 | 0,115 |
| 5 | fr · amour · peu de lignes répétées | 1446 | fr | 1 | amour | romantique | 0,618 | 0,13 |
| 6 | es · peu d’indices thématiques · peu de lignes répétées | 19311 | es | 1 | nostalgie | joyeux | 0,62 | 0,141 |
| 7 | es · amour · peu de lignes répétées | 11035 | es | 1 | amour | romantique | 0,622 | 0,118 |
| 8 | es · solitude · peu de lignes répétées | 6382 | es | 1 | solitude | triste | 0,646 | 0,099 |
| 9 | pt · amour · peu de lignes répétées | 13173 | pt | 1 | amour | romantique | 0,626 | 0,138 |
| 10 | pt · nostalgie · peu de lignes répétées | 2927 | pt | 1 | nostalgie | mélancolique | 0,652 | 0,114 |
| 11 | pt · peu d’indices thématiques · peu de lignes répétées | 23512 | pt | 1 | spiritualité | joyeux | 0,611 | 0,173 |
| 12 | de · peu d’indices thématiques · peu de lignes répétées | 7633 | de | 1 | fête | joyeux | 0,673 | 0,144 |
| 13 | de · solitude · peu de lignes répétées | 574 | de | 1 | solitude | triste | 0,677 | 0,131 |
| 14 | de · amour · peu de lignes répétées | 991 | de | 1 | amour | mélancolique | 0,668 | 0,134 |
| 15 | it · amour · peu de lignes répétées | 1121 | it | 1 | amour | romantique | 0,669 | 0,121 |
| 16 | it · peu d’indices thématiques · peu de lignes répétées | 1990 | it | 1 | nostalgie | joyeux | 0,658 | 0,134 |
| 17 | it · solitude · peu de lignes répétées | 697 | it | 1 | solitude | joyeux | 0,679 | 0,102 |
| 18 | nl · peu d’indices thématiques · peu de lignes répétées | 1840 | nl | 1 | solitude | joyeux | 0,602 | 0,117 |
| 19 | nl · amour · peu de lignes répétées | 255 | nl | 1 | amour | romantique | 0,624 | 0,078 |
| 20 | nl · tristesse · peu de lignes répétées | 86 | nl | 1 | tristesse | joyeux | 0,619 | 0,085 |
| 21 | ru · spiritualité · peu de lignes répétées | 22 | ru | 1 | spiritualité | romantique | 0,74 | 0,116 |
| 22 | ru · peu d’indices thématiques · peu de lignes répétées | 1527 | ru | 1 | tristesse | apaisé | 0,661 | 0,183 |
| 23 | ru · amour · peu de lignes répétées | 215 | ru | 1 | amour | mélancolique | 0,667 | 0,17 |

## Exemples et contrôle qualitatif

| track_id | langue | indices | negations | mood_incertain |
| --- | --- | --- | --- | --- |
| 00018d1e-0863-4c8b-a77f-1c12ec084485 | de | {"tristesse": ["weinen"], "triste": ["traurig"]} | 0 | False |
| 000070fb-2ea6-4643-b0db-498ee8cb197e | en | {"espoir": ["believe"]} | 0 | True |
| 000ab7be-3cec-4b51-b42c-1cb5dd77c95f | es | {"amour": ["amor"]} | 0 | True |
| 00059a14-84a6-44f1-b08d-0042a05d0a42 | fr | {"solitude": ["seule"], "triste": ["triste"]} | 0 | True |
| 001d62ac-c9ba-4d4d-9523-75609940437d | it | {"vie quotidienne": ["caffè"]} | 0 | True |
| 00a97d6b-c4cf-4e22-bb0e-eaf47fb0c06b | multilingue | {"joyeux": ["happy"]} | 0 | False |
| 00831209-a7a8-4feb-8326-dbd46eefef27 | nl | {"amour": ["liefde"], "tristesse": ["verdriet"]} | 0 | True |
| 00015e3d-c626-4808-895b-f532f043d0c7 | pt | {"amour": ["amor"]} | 0 | True |
| 01376a87-6349-4ab5-ad52-917f7f61a799 | ru | {"spiritualité": ["бог"]} | 0 | True |

| track_id | langue | début | indices | negations | mood_incertain |
| --- | --- | --- | --- | --- | --- |
| 000070fb-2ea6-4643-b0db-498ee8cb197e | en | Be my woman, girl I'll be your man Be my woman, girl I'll be your man (yo)  Yes, | {"espoir": ["believe"]} | 0 | True |
| 00007a5b-63c7-4898-9092-a1bfb8c96bc4 | en | Like a fly to a spider, you're under the spell  It's the game and the liar, for thos | {} | 0 | True |
| 0000d4c8-0483-4c36-8f73-34673cdec1c5 | en | Братан, ты знаeшь, что нeмцы пьют пиво на Октобeрфeстe И что? — Пью пиво — всeгда Hey | {"fête": ["party"]} | 0 | True |
| 0000f98b-feb8-4755-9621-10ddd05f6e82 | en | I've been really tryin', baby Tryin' to hold back this feeling for so long And if y | {"amour": ["love"]} | 0 | True |
| 00013446-64ab-4553-8e99-684410a447fe | en | You've got me all in my feelings Girl, I know that you're tired  From running throu | {"rupture": ["break up"]} | 0 | True |
| 0000738c-06f2-4469-8b38-bc55a09cd73c | fr | Tony Montana, Tony Montana Tony Montana des Tony Montana Tony Montana, Tony Montana | {} | 0 | True |
| 0000a819-f2d5-43be-ab93-a7101b5a098e | fr | Toi Eh, tu penses affronter le best T'as trop tapé la roupette, hein Là j'dois rec | {} | 0 | True |
| 0001d1f0-8056-4f38-9bd9-d4ae49c06cba | fr | Pourquoi la vérité fait fuir les hommes? (Les hommes) Pourquoi l'oseille noircit mon | {} | 0 | True |
| 0002c38e-5eb0-4a82-9745-f8181bb63590 | fr | J'viens à peine de l'avoir, et vous voulez déjà me la prendre Même si, avec elle, je  | {} | 0 | True |
| 00059a14-84a6-44f1-b08d-0042a05d0a42 | fr | Ce soir, j'vais tout de dire C'qui m'fait des nœuds, des boules au ventre J'ai l'cœ | {"solitude": ["seule"], "triste": ["triste"]} | 0 | True |
| 003f94be-3c41-4274-89e2-8a04d5709e80 | multilingue | Never can say goodbye (never can say goodbye, girl) No, no, no, no, I Never can say | {} | 0 | True |
| 005d051c-3e75-4b93-a48a-be0cd058a843 | multilingue | y aquí vamos de nuevo  Para todos los insuperables  De Guatemala  Estados Unidos y el | {} | 0 | True |
| 0078828c-d60f-450a-a7aa-b272728891cf | multilingue | Chez moi y a une piscine Mais elle est pas pour toi À moins que j'te dessine Et qu | {} | 0 | True |
| 00b13808-a6a6-4a81-9639-4f783ced76c9 | multilingue | Na na na na, na na na na, hey hey hey, goodbye He'll never love you, the way that I  | {"amour": ["love"]} | 0 | True |
| 0107a6e9-8e88-472f-92e4-30bd3fa66a3f | multilingue | Na, na-na-na, na-na-na, na-na, na-hey Na-na-na, na-na-na, na-na, na-hey Na, na-na-n | {} | 0 | True |

Deux contre-exemples vérifiés dans les extraits du catalogue : sur a1eca364-f367-4175-8dc9-88692e89b3e3, « for God’s sake » déclenche spiritualité à cause de « god », alors que la formule sert ici d’exclamation. Sur 389bca78-120d-42c5-a983-3e2d9700ff03, « I hope you die » déclenche le thème espoir alors que le souhait est hostile. Le lexique de mood ne lui attribue pas automatiquement une émotion optimiste.

## Validation de la fusion

| scenario | Playlists | Recall initial | NDCG initial | Recall paroles | NDCG paroles | Recall lexiques | NDCG lexiques | Recall LSA | NDCG LSA |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| first10_notitle | 516 | 0,146525 | 0,177564 | 0,146639 | 0,177389 | 0,146612 | 0,177576 | 0,146211 | 0,177142 |
| first5_notitle | 507 | 0,146146 | 0,173081 | 0,145817 | 0,172798 | 0,145672 | 0,172931 | 0,145423 | 0,172755 |
| title_first1 | 487 | 0,102025 | 0,142673 | 0,102191 | 0,142939 | 0,10199 | 0,142797 | 0,102195 | 0,142909 |
| title_first10 | 2500 | 0,140056 | 0,166892 | 0,140417 | 0,16729 | 0,140206 | 0,167061 | 0,140055 | 0,167359 |
| title_only | 501 | 0,008093 | 0,012488 | 0,008093 | 0,012488 | 0,008093 | 0,012488 | 0,008093 | 0,012488 |
| title_random25 | 489 | 0,221426 | 0,286736 | 0,22176 | 0,285994 | 0,221697 | 0,286485 | 0,221895 | 0,286148 |
| Ensemble | 5000 | 0,132372 | 0,162512 | 0,13258 | 0,162617 | 0,132431 | 0,16257 | 0,132328 | 0,162634 |

Le bonus est actif pour 3848 playlists. Même liste de 500 candidats, top 50 et six scénarios. Au score RRF divisé par son maximum on ajoute 0,04 fois la moyenne des six compatibilités (langue, thèmes, mood, LSA, profils globaux, profil local). Les composantes sans indice valent zéro. Les poids sont fixes. Le scoreur prend la moyenne des playlists. Les poids RRF existants avaient été réglés sur cette validation.

Les colonnes « lexiques » testent uniquement la langue, les thèmes et les moods. Les colonnes « LSA » testent uniquement la similarité latente de mots, de bigrammes et de concepts lexicaux partagés entre langues. Cette représentation légère peut surtout reconnaître la langue ; elle ne bénéficie pas d’un alignement neuronal préentraîné. Les scores décrivent l’expression écrite. La validation mesure la recommandation ; aucune annotation ne permet de noter le mood ou le genre.

## Résultat et utilisation

Sur 5000 playlists, la variation avec tous les signaux est de +0.000208 en Recall@50 et +0.000105 en NDCG@50. Ces écarts concernent ce bonus fixe et ce découpage, sans mesure indépendante sur le test.

Depuis la racine, exécuter `python -m src.lyrics_experiment`. La commande crée le cache dans `artifacts/lyrics_text/` puis réutilise les caractéristiques au lancement suivant si les données, le découpage et la méthode sont identiques. Le fichier `morceaux.parquet` contient les vecteurs, les indices lexicaux explicatifs, les indicateurs de qualité et les groupes. Les dimensions des vecteurs suivent LANGS, THEMES et MOODS dans `src/lyrics_lexicons.py`. Les identifiants hors de ce cache reçoivent un vecteur neutre.

Dans le reranker, construire `lyrics = LyricsFeatures(CACHE / "morceaux.parquet")` depuis `src.lyrics_features` avec le chemin du cache du découpage approprié, puis passer `lyrics=lyrics` à `build_features`. Pour un nouveau holdout, réajuster les méthodes apprises sur son propre apprentissage.
