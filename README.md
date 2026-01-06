# Self-Critic RAG

Ce projet implémente un **système de Retrieval-Augmented Generation (RAG)** permettant à un modèle de langage de répondre **uniquement à partir de documents fournis**, sans halluciner d’informations absentes.

L’objectif est de construire une architecture RAG simple, modulaire et extensible, proche d’un usage réel.

## Fonctionnalités

- Ingestion de documents PDF
- Segmentation des documents en chunks
- Génération d’embeddings (Sentence-Transformers)
- Indexation vectorielle avec FAISS
- Recherche sémantique (retrieval)
- Génération de réponses via un LLM (OpenAI ou HuggingFace)
- Refus explicite de répondre lorsque l’information n’est pas présente

## Architecture

Le pipeline suit les étapes suivantes :

Documents → Extraction → Segmentation → Embeddings → Index FAISS → Retrieval → Contexte → LLM

Chaque étape est isolée dans un module dédié afin de faciliter la maintenance et l’évolution du projet.

## Utilisation

1.    ```dans le terminal```
Installer les librairies requises qui se trouvent dans le fichier : requirement.txt.    Vous aurez également besoin d'une clé API d'openai.
   lancer le Programme avec : python -m src.main
2. suivre les instructions qui s'afficherons dans le terminal
3. commencer toujours par l'instruction ```ajouter``` pour avoir aumoins un document sur lequel le sytème ira recueillir les informations.

