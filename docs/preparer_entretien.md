# Préparer l'entretien

## En 30 secondes

« J'ai construit un moteur qui décide combien commander chaque semaine pour 2 450 produits d'un magasin Walmart. Il prévoit une fourchette de ventes, optimise les commandes, et je l'ai rejoué sur une année jamais vue. Il coûte 7 % de moins qu'une règle de tableur bien réglée, sous mes hypothèses de coût. J'ai surtout appris d'où vient le gain : de la prévision quand le budget est libre, de l'optimisation quand il manque. »

## Phrases pour le CV

- Moteur de décision des ventes (données M5, Walmart) : prévision probabiliste de 2 450 produits, programmation dynamique et rejeu sur un an, coût réduit de 7 % face à une règle de gestion réglée (coûts supposés, intervalle 4 à 10 %).
- Comparaison de SARIMAX, d'un modèle bayésien hiérarchique, de LightGBM et d'un LSTM ; effet du prix estimé par économétrie de panel (Poisson à effets fixes) ; API FastAPI, Streamlit, assistant à LLM local.

## Les questions probables

**Pourquoi seulement 7 % ?** Parce que la référence est honnête. Face à une règle de tableur non réglée, le gain serait de 13 % (273 contre 316 k$). J'ai réglé son stock de sécurité et son lot de commande sur l'année de validation.

**Pourquoi le deep learning n'est-il pas retenu ?** Il est aussi précis que LightGBM, mais le mélange des deux n'apportait pas d'économie nette en validation. Sur le test, il aurait apporté 0,9 %. J'ai gardé la règle fixée avant.

**Pourquoi SARIMAX est-il mauvais ?** Un modèle par produit, trois ans de données bruitées : trop peu d'information par série. Le bayésien et LightGBM partagent l'information entre produits.

**À quoi sert la programmation dynamique si elle n'apporte que 0,5 % ?** Sans contrainte, une bonne règle (s, S) est presque optimale, c'est un résultat classique. Avec un budget limité, il faut arbitrer entre produits : là, elle évite environ 20 % du coût.

**Qu'est-ce que le multiplicateur de Lagrange ?** La valeur d'un dollar de budget en plus. À 80 % du budget, il vaut en moyenne 0,11 $.

**Votre effet du prix est-il causal ?** C'est la meilleure comparaison que les données permettent : même produit, même semaine, prix différents selon le magasin. Mais une remise locale peut répondre à un surplus local. Le test d'anticipation est à la limite pour deux rayons. Je conclus sur le signe de la décision, pas sur un prix optimal.

**Pourquoi −3,3 ?** Avec une marge m, une petite baisse de prix rapporte si l'élasticité dépasse 1/m en valeur absolue : 1/0,30 = 3,3.

**Qu'est-ce que le CRPS ?** L'erreur d'une loi de probabilité entière. Pour une prévision à un seul chiffre, il se réduit à l'erreur absolue.

**Que fait la correction conforme ?** Je regarde où sont tombées les ventes passées dans les lois prévues, et je corrige la loi. Ici elle change peu, car les modèles étaient déjà bien calibrés (90,6 % avant, 89,8 % après pour LightGBM).

**Pourquoi un LLM ?** Pour lire la question, rien d'autre. Il a déjà inventé des chiffres et inversé une hausse en baisse : le code vérifie les nombres et écrit la réponse.

**Qu'avez-vous découvert dans les données ?** Le plus gros magasin, CA_3, avait un effet du prix à l'envers. J'ai vérifié sur trois autres copies, comparé avec les magasins voisins, puis changé de magasin.

## À ne pas dire

- « J'ai économisé 21 000 $ » : c'est un rejeu avec des coûts supposés.
- « Le prix optimal est… » : les données ne le permettent pas.
- « Mes modèles tournent en production ».

## À savoir refaire au tableau

1. L'équation de la programmation dynamique et la définition de l'état.
2. Le niveau de service du vendeur de journaux : coût de rupture / (coût de rupture + coût de stock).
3. Pourquoi l'effet fixe produit × semaine élimine une promotion nationale.
