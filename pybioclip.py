import torch
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
import os
import sys
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import re
import math
import argparse

# BioCLIP
from bioclip.predict import BaseClassifier, CustomLabelsClassifier

# Scikit-Learn
import sklearn.model_selection
import sklearn.pipeline
import sklearn.preprocessing
import sklearn.neighbors
import sklearn.svm
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score, 
    balanced_accuracy_score, 
    confusion_matrix, 
    classification_report,
    top_k_accuracy_score
)

# --- Configuration ---
SEED = 42
np.random.seed(SEED)
# Update these paths as needed
DATA_NAME = "/home/jquinto/projects/aip-gwtaylor/jquinto/scratch/lifeplan_cropped_images_tax" 
METADATA_FILE = "metadata.csv" 
BATCH_SIZE = 64
NUM_WORKERS = 8 
FOLD = 0 
NUM_FOLDS = 10
LOAD_EMBEDDINGS = False # Set to True after first run to save time
train_SVM = True
train_zero_shot = True
train_simple_shot = True

# Taxonomic Mapping Configuration
TAXONOMIC_RANKS = {
        'Insecta': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': np.nan, 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Nematocera': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Nematocera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Chironomidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Nematocera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Chironomoidea', 'family': 'Chironomidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Hexapoda': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': np.nan, 'order': np.nan, 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Ichneumonoidea': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': 'Apocrita', 'infraorder': 'Parasitica', 'custom': np.nan, 'superfamily': 'Ichneumonoidea', 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Heleomyzidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Sphaeroceroidea', 'family': 'Heleomyzidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Entomobryomorpha': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Collembola', 'order': 'Entomobryomorpha', 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Chironomoidea': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Nematocera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Chironomoidea', 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Polleniidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Oestroidea', 'family': 'Polleniidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Brachycera': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Sciaroidea': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Nematocera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Sciaroidea', 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Oestroidea': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Oestroidea', 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Muscoidea': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Muscoidea', 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Diptera': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Trichoceridae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Nematocera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Trichoceroidea', 'family': 'Trichoceridae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Sciaridae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Nematocera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Sciaroidea', 'family': 'Sciaridae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Cicadellidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hemiptera', 'suborder': 'Auchenorrhyncha', 'infraorder': 'Cicadomorpha', 'custom': np.nan, 'superfamily': 'Membracoidea', 'family': 'Cicadellidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Ichneumonidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': 'Apocrita', 'infraorder': 'Parasitica', 'custom': np.nan, 'superfamily': 'Ichneumonoidea', 'family': 'Ichneumonidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Hemiptera': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hemiptera', 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Arthropoda': {'phylum': 'Arthropoda', 'subphylum': np.nan, 'class': np.nan, 'order': np.nan, 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Polyphaga': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Coleoptera', 'suborder': 'Polyphaga', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Dolichopodidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Empidoidea', 'family': 'Dolichopodidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Aculeata': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': 'Apocrita', 'infraorder': 'Aculeata', 'custom': np.nan, 'superfamily': np.nan, 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Rhagionidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Tabanoidea', 'family': 'Rhagionidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Elateridae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Coleoptera', 'suborder': 'Polyphaga', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Elateroidea', 'family': 'Elateridae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Formicidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': 'Apocrita', 'infraorder': 'Aculeata', 'custom': np.nan, 'superfamily': 'Vespoidea', 'family': 'Formicidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Myrmicinae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': 'Apocrita', 'infraorder': 'Aculeata', 'custom': np.nan, 'superfamily': 'Vespoidea', 'family': 'Formicidae', 'subfamily': 'Myrmicinae', 'genus': np.nan, 'species': np.nan},
        'Parasitica': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': 'Apocrita', 'infraorder': 'Parasitica', 'custom': np.nan, 'superfamily': np.nan, 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Coleoptera': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Coleoptera', 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'microlepidoptera': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Lepidoptera', 'suborder': np.nan, 'infraorder': np.nan, 'custom': 'microlepidoptera', 'superfamily': np.nan, 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Symphyta': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': 'Symphyta', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Heteroptera': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hemiptera', 'suborder': 'Heteroptera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Formicinae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': 'Apocrita', 'infraorder': 'Aculeata', 'custom': np.nan, 'superfamily': 'Vespoidea', 'family': 'Formicidae', 'subfamily': 'Formicinae', 'genus': np.nan, 'species': np.nan},
        'Vespidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': 'Apocrita', 'infraorder': 'Aculeata', 'custom': np.nan, 'superfamily': 'Vespoidea', 'family': 'Vespidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Proctotrupidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': 'Apocrita', 'infraorder': 'Parasitica', 'custom': np.nan, 'superfamily': 'Proctotrupoidea', 'family': 'Proctotrupidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Vespula': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': 'Apocrita', 'infraorder': 'Aculeata', 'custom': np.nan, 'superfamily': 'Vespoidea', 'family': 'Vespidae', 'subfamily': 'Vespinae', 'genus': 'Vespula', 'species': np.nan},
        'Psocodea': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Psocodea', 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Cantharidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Coleoptera', 'suborder': 'Polyphaga', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Elateroidea', 'family': 'Cantharidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Poduromorpha': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Collembola', 'order': 'Poduromorpha', 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Diapriidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': 'Apocrita', 'infraorder': 'Parasitica', 'custom': np.nan, 'superfamily': 'Diaprioidea', 'family': 'Diapriidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Tipuloidea': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Nematocera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Tipuloidea', 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Lepidoptera': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Lepidoptera', 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Curculionoidea': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Coleoptera', 'suborder': 'Polyphaga', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Curculionoidea', 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Aphididae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hemiptera', 'suborder': 'Sternorrhyncha', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Aphidoidea', 'family': 'Aphididae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Auchenorrhyncha': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hemiptera', 'suborder': 'Auchenorrhyncha', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Elateroidea': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Coleoptera', 'suborder': 'Polyphaga', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Elateroidea', 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Phoridae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Platypezoidea', 'family': 'Phoridae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Apocrita': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': 'Apocrita', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Mycetophilidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Nematocera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Sciaroidea', 'family': 'Mycetophilidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Curculionidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Coleoptera', 'suborder': 'Polyphaga', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Curculionoidea', 'family': 'Curculionidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Sternorrhyncha': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hemiptera', 'suborder': 'Sternorrhyncha', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Pompilidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': 'Apocrita', 'infraorder': 'Aculeata', 'custom': np.nan, 'superfamily': 'Vespoidea', 'family': 'Pompilidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Hymenoptera': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Trichoptera': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Trichoptera', 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Ceratopogonidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Nematocera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Chironomoidea', 'family': 'Ceratopogonidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Opiliones': {'phylum': 'Arthropoda', 'subphylum': np.nan, 'class': 'Arachnida', 'order': 'Opiliones', 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Braconidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': 'Apocrita', 'infraorder': 'Parasitica', 'custom': np.nan, 'superfamily': 'Ichneumonoidea', 'family': 'Braconidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Evaniidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': 'Apocrita', 'infraorder': 'Parasitica', 'custom': np.nan, 'superfamily': 'Evanioidea', 'family': 'Evaniidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Tabanidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Tabanoidea', 'family': 'Tabanidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Apoidea': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': 'Apocrita', 'infraorder': 'Aculeata', 'custom': np.nan, 'superfamily': 'Apoidea', 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Arionidae': {'phylum': 'Mollusca', 'subphylum': np.nan, 'class': 'Gastropoda', 'order': 'Stylommatophora', 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Arionoidea', 'family': 'Arionidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Limoniidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Nematocera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Tipuloidea', 'family': 'Limoniidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Araneae': {'phylum': 'Arthropoda', 'subphylum': np.nan, 'class': 'Arachnida', 'order': 'Araneae', 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Mecoptera': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Mecoptera', 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Syrphinae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Syrphoidea', 'family': 'Syrphidae', 'subfamily': 'Syrphinae', 'genus': np.nan, 'species': np.nan},
        'Scarabaeoidea': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Coleoptera', 'suborder': 'Polyphaga', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Scarabaeoidea', 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Trixagus': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Coleoptera', 'suborder': 'Polyphaga', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Elateroidea', 'family': 'Throscidae', 'subfamily': np.nan, 'genus': 'Trixagus', 'species': np.nan},
        'Geometridae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Lepidoptera', 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Geometroidea', 'family': 'Geometridae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Pentatomomorpha': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hemiptera', 'suborder': 'Heteroptera', 'infraorder': 'Pentatomomorpha', 'custom': np.nan, 'superfamily': np.nan, 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Ectobius': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Blattodea', 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': 'Ectobiidae', 'subfamily': np.nan, 'genus': 'Ectobius', 'species': np.nan},
        'Microgastrinae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': 'Apocrita', 'infraorder': 'Parasitica', 'custom': np.nan, 'superfamily': 'Ichneumonoidea', 'family': 'Braconidae', 'subfamily': 'Microgastrinae', 'genus': np.nan, 'species': np.nan},
        'Tipula': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Nematocera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Tipuloidea', 'family': 'Tipulidae', 'subfamily': 'Tipulinae', 'genus': 'Tipula', 'species': np.nan},
        'Bombus': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': 'Apocrita', 'infraorder': 'Aculeata', 'custom': np.nan, 'superfamily': 'Apoidea', 'family': 'Apidae', 'subfamily': 'Apinae', 'genus': 'Bombus', 'species': np.nan},
        'All Labels Unknown': {'phylum': np.nan, 'subphylum': np.nan, 'class': np.nan, 'order': np.nan, 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Strepsiptera': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Strepsiptera', 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Collembola': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Collembola', 'order': np.nan, 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Empidoidea': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Empidoidea', 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Syrphidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Syrphoidea', 'family': 'Syrphidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Psychodidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Nematocera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Psychodoidea', 'family': 'Psychodidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Pipunculidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Syrphoidea', 'family': 'Pipunculidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Proctotrupoidea': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': 'Apocrita', 'infraorder': 'Parasitica', 'custom': np.nan, 'superfamily': 'Proctotrupoidea', 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Thysanoptera': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Thysanoptera', 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Cicadomorpha': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hemiptera', 'suborder': 'Auchenorrhyncha', 'infraorder': 'Cicadomorpha', 'custom': np.nan, 'superfamily': np.nan, 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Chalcidoidea': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': 'Apocrita', 'infraorder': 'Parasitica', 'custom': np.nan, 'superfamily': 'Chalcidoidea', 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Symphypleona': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Collembola', 'order': 'Symphypleona', 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Cerambycidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Coleoptera', 'suborder': 'Polyphaga', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Chrysomeloidea', 'family': 'Cerambycidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Pipiza': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Syrphoidea', 'family': 'Syrphidae', 'subfamily': 'Pipizinae', 'genus': 'Pipiza', 'species': np.nan},
        'Gelis': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': 'Apocrita', 'infraorder': 'Parasitica', 'custom': np.nan, 'superfamily': 'Ichneumonoidea', 'family': 'Ichneumonidae', 'subfamily': 'Phygadeuontinae', 'genus': 'Gelis', 'species': np.nan},
        'Chrysidinae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': 'Apocrita', 'infraorder': 'Aculeata', 'custom': np.nan, 'superfamily': 'Chrysidoidea', 'family': 'Chrysididae', 'subfamily': 'Chrysidinae', 'genus': np.nan, 'species': np.nan},
        'Sarcophaga': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Oestroidea', 'family': 'Sarcophagidae', 'subfamily': 'Sarcophaginae', 'genus': 'Sarcophaga', 'species': np.nan},
        'Cecidomyiidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Nematocera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Sciaroidea', 'family': 'Cecidomyiidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Baccha elongata': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Syrphoidea', 'family': 'Syrphidae', 'subfamily': 'Syrphinae', 'genus': 'Baccha', 'species': 'Baccha elongata'},
        'Phalangiidae': {'phylum': 'Arthropoda', 'subphylum': np.nan, 'class': 'Arachnida', 'order': 'Opiliones', 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': 'Phalangiidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Haematopota': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Tabanoidea', 'family': 'Tabanidae', 'subfamily': 'Tabaninae', 'genus': 'Haematopota', 'species': np.nan},
        'Silphidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Coleoptera', 'suborder': 'Polyphaga', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Staphylinoidea', 'family': 'Silphidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Gelis areator': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': 'Apocrita', 'infraorder': 'Parasitica', 'custom': np.nan, 'superfamily': 'Ichneumonoidea', 'family': 'Ichneumonidae', 'subfamily': 'Phygadeuontinae', 'genus': 'Gelis', 'species': 'Gelis areator'},
        'Vespula rufa': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': 'Apocrita', 'infraorder': 'Aculeata', 'custom': np.nan, 'superfamily': 'Vespoidea', 'family': 'Vespidae', 'subfamily': 'Vespinae', 'genus': 'Vespula', 'species': 'Vespula rufa'},
        'Coccinellinae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Coleoptera', 'suborder': 'Polyphaga', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Cucujoidea', 'family': 'Coccinellidae', 'subfamily': 'Coccinellinae', 'genus': np.nan, 'species': np.nan},
        'Sphaeroceridae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Sphaeroceroidea', 'family': 'Sphaeroceridae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Asilidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Asiloidea', 'family': 'Asilidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Arachnida': {'phylum': 'Arthropoda', 'subphylum': None, 'class': 'Arachnida', 'order': np.nan, 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Neuroptera': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Neuroptera', 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Muscidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Muscoidea', 'family': 'Muscidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Araneidae': {'phylum': 'Arthropoda', 'subphylum': np.nan, 'class': 'Arachnida', 'order': 'Araneae', 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': 'Araneidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Hemerobiidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Neuroptera', 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': 'Hemerobiidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Chrysopsinae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Tabanoidea', 'family': 'Tabanidae', 'subfamily': 'Chrysopsinae', 'genus': np.nan, 'species': np.nan},
        'Tipulidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Nematocera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Tipuloidea', 'family': 'Tipulidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Anisopodidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Nematocera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Anisopodoidea', 'family': 'Anisopodidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Chrysis fulgida': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': 'Apocrita', 'infraorder': 'Aculeata', 'custom': np.nan, 'superfamily': 'Chrysidoidea', 'family': 'Chrysididae', 'subfamily': 'Chrysidinae', 'genus': 'Chrysis', 'species': 'Chrysis fulgida'},
        'Tenthredinidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': 'Symphyta', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Tenthredinoidea', 'family': 'Tenthredinidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Pentatomoidea': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hemiptera', 'suborder': 'Heteroptera', 'infraorder': 'Pentatomomorpha', 'custom': np.nan, 'superfamily': 'Pentatomoidea', 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Hippoboscidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Hippoboscoidea', 'family': 'Hippoboscidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Hybotidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Empidoidea', 'family': 'Hybotidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Dermaptera': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Dermaptera', 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Aphrophoridae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hemiptera', 'suborder': 'Auchenorrhyncha', 'infraorder': 'Cicadomorpha', 'custom': np.nan, 'superfamily': 'Cercopoidea', 'family': 'Aphrophoridae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Staphylinidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Coleoptera', 'suborder': 'Polyphaga', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Staphylinoidea', 'family': 'Staphylinidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Platygastroidea': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': 'Apocrita', 'infraorder': 'Parasitica', 'custom': np.nan, 'superfamily': 'Platygastroidea', 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Sylvicola': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Nematocera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Anisopodoidea', 'family': 'Anisopodidae', 'subfamily': 'Anisopodinae', 'genus': 'Sylvicola', 'species': np.nan},
        'Calliphoridae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Oestroidea', 'family': 'Calliphoridae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Sarcoptiformes': {'phylum': 'Arthropoda', 'subphylum': np.nan, 'class': 'Arachnida', 'order': 'Sarcoptiformes', 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Chrysididae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': 'Apocrita', 'infraorder': 'Aculeata', 'custom': np.nan, 'superfamily': 'Chrysidoidea', 'family': 'Chrysididae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Vespinae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': 'Apocrita', 'infraorder': 'Aculeata', 'custom': np.nan, 'superfamily': 'Vespoidea', 'family': 'Vespidae', 'subfamily': 'Vespinae', 'genus': np.nan, 'species': np.nan},
        'Asiloidea': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Asiloidea', 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Nabidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hemiptera', 'suborder': 'Heteroptera', 'infraorder': 'Cimicomorpha', 'custom': np.nan, 'superfamily': 'Naboidea', 'family': 'Nabidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Sarcophagidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Oestroidea', 'family': 'Sarcophagidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Bombus terrestris': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': 'Apocrita', 'infraorder': 'Aculeata', 'custom': np.nan, 'superfamily': 'Apoidea', 'family': 'Apidae', 'subfamily': 'Apinae', 'genus': 'Bombus', 'species': 'Bombus terrestris'},
        'Papilionoidea': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Lepidoptera', 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Papilionoidea', 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Chrysotoxum': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Syrphoidea', 'family': 'Syrphidae', 'subfamily': 'Syrphinae', 'genus': 'Chrysotoxum', 'species': np.nan},
        'Tenthredinoidea': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': 'Symphyta', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Tenthredinoidea', 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Diaprioidea': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': 'Apocrita', 'infraorder': 'Parasitica', 'custom': np.nan, 'superfamily': 'Diaprioidea', 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Tachinidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Oestroidea', 'family': 'Tachinidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Loricula': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hemiptera', 'suborder': 'Heteroptera', 'infraorder': 'Cimicomorpha', 'custom': np.nan, 'superfamily': 'Microphysoidea', 'family': 'Microphysidae', 'subfamily': np.nan, 'genus': 'Loricula', 'species': np.nan},
        'Plecoptera': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Plecoptera', 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Cercopoidea': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hemiptera', 'suborder': 'Auchenorrhyncha', 'infraorder': 'Cicadomorpha', 'custom': np.nan, 'superfamily': 'Cercopoidea', 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Carnoidea': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Carnoidea', 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Chrysopidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Neuroptera', 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': 'Chrysopidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Acrididae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Orthoptera', 'suborder': 'Caelifera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': 'Acrididae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Noctuoidea': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Lepidoptera', 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Noctuoidea', 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Coccinella septempunctata': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Coleoptera', 'suborder': 'Polyphaga', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Cucujoidea', 'family': 'Coccinellidae', 'subfamily': 'Coccinellinae', 'genus': 'Coccinella', 'species': 'Coccinella septempunctata'},
        'Cylindromyia': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Oestroidea', 'family': 'Tachinidae', 'subfamily': 'Phasiinae', 'genus': 'Cylindromyia', 'species': np.nan},
        'Pimplinae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': 'Apocrita', 'infraorder': 'Parasitica', 'custom': np.nan, 'superfamily': 'Ichneumonoidea', 'family': 'Ichneumonidae', 'subfamily': 'Pimplinae', 'genus': np.nan, 'species': np.nan},
        'Oedemeridae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Coleoptera', 'suborder': 'Polyphaga', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Tenebrionoidea', 'family': 'Oedemeridae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Melitaea athalia': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Lepidoptera', 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Papilionoidea', 'family': 'Nymphalidae', 'subfamily': 'Nymphalinae', 'genus': 'Melitaea', 'species': 'Melitaea athalia'},
        'Empididae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Empidoidea', 'family': 'Empididae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Micropezidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Nerioidea', 'family': 'Micropezidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Satyrinae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Lepidoptera', 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Papilionoidea', 'family': 'Nymphalidae', 'subfamily': 'Satyrinae', 'genus': np.nan, 'species': np.nan},
        'Psilidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Diopsoidea', 'family': 'Psilidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Tabanoidea': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Tabanoidea', 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Phorinae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Platypezoidea', 'family': 'Phoridae', 'subfamily': 'Phorinae', 'genus': np.nan, 'species': np.nan},
        'Cynipoidea': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': 'Apocrita', 'infraorder': 'Parasitica', 'custom': np.nan, 'superfamily': 'Cynipoidea', 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Mesostigmata': {'phylum': 'Arthropoda', 'subphylum': np.nan, 'class': 'Arachnida', 'order': 'Mesostigmata', 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Therevidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Asiloidea', 'family': 'Therevidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Chrysotoxum bicinctum': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Syrphoidea', 'family': 'Syrphidae', 'subfamily': 'Syrphinae', 'genus': 'Chrysotoxum', 'species': 'Chrysotoxum bicinctum'},
        'Chaoboridae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Nematocera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Culicoidea', 'family': 'Chaoboridae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Berytidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hemiptera', 'suborder': 'Heteroptera', 'infraorder': 'Pentatomomorpha', 'custom': np.nan, 'superfamily': 'Lygaeoidea', 'family': 'Berytidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Episyrphus balteatus': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Syrphoidea', 'family': 'Syrphidae', 'subfamily': 'Syrphinae', 'genus': 'Episyrphus', 'species': 'Episyrphus balteatus'},
        'Brentidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Coleoptera', 'suborder': 'Polyphaga', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Curculionoidea', 'family': 'Brentidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Pollenia': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Oestroidea', 'family': 'Polleniidae', 'subfamily': np.nan, 'genus': 'Pollenia', 'species': np.nan},
        'Trichocera': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Nematocera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Trichoceroidea', 'family': 'Trichoceridae', 'subfamily': 'Trichocerinae', 'genus': 'Trichocera', 'species': np.nan},
        'Nabis': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hemiptera', 'suborder': 'Heteroptera', 'infraorder': 'Cimicomorpha', 'custom': np.nan, 'superfamily': 'Naboidea', 'family': 'Nabidae', 'subfamily': 'Nabinae', 'genus': 'Nabis', 'species': np.nan},
        'Pteromalidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': 'Apocrita', 'infraorder': 'Parasitica', 'custom': np.nan, 'superfamily': 'Chalcidoidea', 'family': 'Pteromalidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Lonchaeidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Tephritoidea', 'family': 'Lonchaeidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Bibionidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Nematocera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Bibionoidea', 'family': 'Bibionidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Psylloidea': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hemiptera', 'suborder': 'Sternorrhyncha', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Psylloidea', 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Agromyzidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Opomyzoidea', 'family': 'Agromyzidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Rhagium': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Coleoptera', 'suborder': 'Polyphaga', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Chrysomeloidea', 'family': 'Cerambycidae', 'subfamily': 'Lepturinae', 'genus': 'Rhagium', 'species': np.nan},
        'Scathophagidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Muscoidea', 'family': 'Scathophagidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Scraptiidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Coleoptera', 'suborder': 'Polyphaga', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Tenebrionoidea', 'family': 'Scraptiidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Xylophagus': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Xylophagoidea', 'family': 'Xylophagidae', 'subfamily': np.nan, 'genus': 'Xylophagus', 'species': np.nan},
        'Anthocoridae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hemiptera', 'suborder': 'Heteroptera', 'infraorder': 'Cimicomorpha', 'custom': np.nan, 'superfamily': 'Cimicoidea', 'family': 'Anthocoridae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Simuliidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Nematocera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Chironomoidea', 'family': 'Simuliidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Gastropoda': {'phylum': 'Mollusca', 'subphylum': np.nan, 'class': 'Gastropoda', 'order': np.nan, 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Rhinophorinae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Oestroidea', 'family': 'Calliphoridae', 'subfamily': 'Rhinophorinae', 'genus': np.nan, 'species': np.nan},
        'Sparasion': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': 'Apocrita', 'infraorder': 'Parasitica', 'custom': np.nan, 'superfamily': 'Platygastroidea', 'family': 'Sparasionidae', 'subfamily': np.nan, 'genus': 'Sparasion', 'species': np.nan},
        'Aphelinidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': 'Apocrita', 'infraorder': 'Parasitica', 'custom': np.nan, 'superfamily': 'Chalcidoidea', 'family': 'Aphelinidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Podistra': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Coleoptera', 'suborder': 'Polyphaga', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Elateroidea', 'family': 'Cantharidae', 'subfamily': 'Cantharinae', 'genus': 'Podistra', 'species': np.nan},
        'Ctenophorinae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Nematocera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Tipuloidea', 'family': 'Tipulidae', 'subfamily': 'Ctenophorinae', 'genus': np.nan, 'species': np.nan},
        'Platycheirus': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Syrphoidea', 'family': 'Syrphidae', 'subfamily': 'Syrphinae', 'genus': 'Platycheirus', 'species': np.nan},
        'Noctuidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Lepidoptera', 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Noctuoidea', 'family': 'Noctuidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Homolobinae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': 'Apocrita', 'infraorder': 'Parasitica', 'custom': np.nan, 'superfamily': 'Ichneumonoidea', 'family': 'Braconidae', 'subfamily': 'Homolobinae', 'genus': np.nan, 'species': np.nan},
        'Culicidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Nematocera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Culicoidea', 'family': 'Culicidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Psyllidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hemiptera', 'suborder': 'Sternorrhyncha', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Psylloidea', 'family': 'Psyllidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Cimicomorpha': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hemiptera', 'suborder': 'Heteroptera', 'infraorder': 'Cimicomorpha', 'custom': np.nan, 'superfamily': np.nan, 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Anisopodoidea': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Nematocera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Anisopodoidea', 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Cucujoidea': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Coleoptera', 'suborder': 'Polyphaga', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Cucujoidea', 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Silvanidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Coleoptera', 'suborder': 'Polyphaga', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Cucujoidea', 'family': 'Silvanidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Elateroides dermestoides': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Coleoptera', 'suborder': 'Polyphaga', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Lymexyloidea', 'family': 'Lymexylidae', 'subfamily': 'Hylecoetinae', 'genus': 'Elateroides', 'species': 'Elateroides dermestoides'},
        'Formica': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': 'Apocrita', 'infraorder': 'Aculeata', 'custom': np.nan, 'superfamily': 'Vespoidea', 'family': 'Formicidae', 'subfamily': 'Formicinae', 'genus': 'Formica', 'species': np.nan},
        'Cimberididae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Coleoptera', 'suborder': 'Polyphaga', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Curculionoidea', 'family': 'Cimberididae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Dendrophagus crenatus': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Coleoptera', 'suborder': 'Polyphaga', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Cucujoidea', 'family': 'Silvanidae', 'subfamily': 'Brontinae', 'genus': 'Dendrophagus', 'species': 'Dendrophagus crenatus'},
        'Limnephilus': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Trichoptera', 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': 'Limnephilidae', 'subfamily': 'Limnephilinae', 'genus': 'Limnephilus', 'species': np.nan},
        'Phygadeuontinae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': 'Apocrita', 'infraorder': 'Parasitica', 'custom': np.nan, 'superfamily': 'Ichneumonoidea', 'family': 'Ichneumonidae', 'subfamily': 'Phygadeuontinae', 'genus': np.nan, 'species': np.nan},
        'Rhagio': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Tabanoidea', 'family': 'Rhagionidae', 'subfamily': 'Rhagioninae', 'genus': 'Rhagio', 'species': np.nan},
        'Proctotrupinae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': 'Apocrita', 'infraorder': 'Parasitica', 'custom': np.nan, 'superfamily': 'Proctotrupoidea', 'family': 'Proctotrupidae', 'subfamily': 'Proctotrupinae', 'genus': np.nan, 'species': np.nan},
        'Lampyris noctiluca': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Coleoptera', 'suborder': 'Polyphaga', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Elateroidea', 'family': 'Lampyridae', 'subfamily': 'Lampyrinae', 'genus': 'Lampyris', 'species': 'Lampyris noctiluca'},
        'Syrphoidea': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Syrphoidea', 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Lonchoptera': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Lonchopteroidea', 'family': 'Lonchopteridae', 'subfamily': np.nan, 'genus': 'Lonchoptera', 'species': np.nan},
        'Nitidulidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Coleoptera', 'suborder': 'Polyphaga', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Cucujoidea', 'family': 'Nitidulidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Clusiidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Opomyzoidea', 'family': 'Clusiidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Leiodidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Coleoptera', 'suborder': 'Polyphaga', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Staphylinoidea', 'family': 'Leiodidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Ichneumoninae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': 'Apocrita', 'infraorder': 'Parasitica', 'custom': np.nan, 'superfamily': 'Ichneumonoidea', 'family': 'Ichneumonidae', 'subfamily': 'Ichneumoninae', 'genus': np.nan, 'species': np.nan},
        'Helophilus': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Syrphoidea', 'family': 'Syrphidae', 'subfamily': 'Eristalinae', 'genus': 'Helophilus', 'species': np.nan},
        'Eristalinae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Syrphoidea', 'family': 'Syrphidae', 'subfamily': 'Eristalinae', 'genus': np.nan, 'species': np.nan},
        'Sphaeroceroidea': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Sphaeroceroidea', 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Heloridae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': 'Apocrita', 'infraorder': 'Parasitica', 'custom': np.nan, 'superfamily': 'Proctotrupoidea', 'family': 'Heloridae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Chloropidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Carnoidea', 'family': 'Chloropidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Chrysops': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Tabanoidea', 'family': 'Tabanidae', 'subfamily': 'Chrysopsinae', 'genus': 'Chrysops', 'species': np.nan},
        'Dolichopodinae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Empidoidea', 'family': 'Dolichopodidae', 'subfamily': 'Dolichopodinae', 'genus': np.nan, 'species': np.nan},
        'Apinae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': 'Apocrita', 'infraorder': 'Aculeata', 'custom': np.nan, 'superfamily': 'Apoidea', 'family': 'Apidae', 'subfamily': 'Apinae', 'genus': np.nan, 'species': np.nan},
        'Tachininae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Oestroidea', 'family': 'Tachinidae', 'subfamily': 'Tachininae', 'genus': np.nan, 'species': np.nan},
        'Tenebrionidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Coleoptera', 'suborder': 'Polyphaga', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Tenebrionoidea', 'family': 'Tenebrionidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Nymphalidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Lepidoptera', 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Papilionoidea', 'family': 'Nymphalidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Dioctriinae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Asiloidea', 'family': 'Asilidae', 'subfamily': 'Dioctriinae', 'genus': np.nan, 'species': np.nan},
        'Coccinellidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Coleoptera', 'suborder': 'Polyphaga', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Cucujoidea', 'family': 'Coccinellidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Vespoidea': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': 'Apocrita', 'infraorder': 'Aculeata', 'custom': np.nan, 'superfamily': 'Vespoidea', 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Blattodea': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Blattodea', 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Chrysomeloidea': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Coleoptera', 'suborder': 'Polyphaga', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Chrysomeloidea', 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Scolytinae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Coleoptera', 'suborder': 'Polyphaga', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Curculionoidea', 'family': 'Curculionidae', 'subfamily': 'Scolytinae', 'genus': np.nan, 'species': np.nan},
        'Raphidioptera': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Raphidioptera', 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Elasmucha ferrugata': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hemiptera', 'suborder': 'Heteroptera', 'infraorder': 'Pentatomomorpha', 'custom': np.nan, 'superfamily': 'Pentatomoidea', 'family': 'Acanthosomatidae', 'subfamily': 'Acanthosomatinae', 'genus': 'Elasmucha', 'species': 'Elasmucha ferrugata'},
        'Lauxaniidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Lauxanioidea', 'family': 'Lauxaniidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Tortricidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Lepidoptera', 'suborder': np.nan, 'infraorder': np.nan, 'custom': 'microlepidoptera', 'superfamily': 'Tortricoidea', 'family': 'Tortricidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Opomyzoidea': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Opomyzoidea', 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Loxocera aristata': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Diopsoidea', 'family': 'Psilidae', 'subfamily': 'Psilinae', 'genus': 'Loxocera', 'species': 'Loxocera aristata'},
        'Eumeninae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': 'Apocrita', 'infraorder': 'Aculeata', 'custom': np.nan, 'superfamily': 'Vespoidea', 'family': 'Vespidae', 'subfamily': 'Eumeninae', 'genus': np.nan, 'species': np.nan},
        'Trichogrammatidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': 'Apocrita', 'infraorder': 'Parasitica', 'custom': np.nan, 'superfamily': 'Chalcidoidea', 'family': 'Trichogrammatidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Heliconiinae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Lepidoptera', 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Papilionoidea', 'family': 'Nymphalidae', 'subfamily': 'Heliconiinae', 'genus': np.nan, 'species': np.nan},
        'Lycaenidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Lepidoptera', 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Papilionoidea', 'family': 'Lycaenidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Isopoda': {'phylum': 'Arthropoda', 'subphylum': np.nan, 'class': 'Malacostraca', 'order': 'Isopoda', 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Limacoidea': {'phylum': 'Mollusca', 'subphylum': np.nan, 'class': 'Gastropoda', 'order': 'Stylommatophora', 'suborder': np.nan, 'infraorder': 'Limacoidei', 'custom': np.nan, 'superfamily': 'Limacoidea', 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Sepsidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Sciomyzoidea', 'family': 'Sepsidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Evanioidea': {'phylum': np.nan, 'subphylum': np.nan, 'class': np.nan, 'order': np.nan, 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Sciomyzidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Sciomyzoidea', 'family': 'Sciomyzidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Dictenidia bimaculata': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Nematocera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Tipuloidea', 'family': 'Tipulidae', 'subfamily': 'Ctenophorinae', 'genus': 'Dictenidia', 'species': 'Dictenidia bimaculata'},
        'Sciomyzinae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Sciomyzoidea', 'family': 'Sciomyzidae', 'subfamily': 'Sciomyzinae', 'genus': np.nan, 'species': np.nan},
        'Baccha': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Syrphoidea', 'family': 'Syrphidae', 'subfamily': 'Syrphinae', 'genus': 'Baccha', 'species': np.nan},
        'Elateroides': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Coleoptera', 'suborder': 'Polyphaga', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Lymexyloidea', 'family': 'Lymexylidae', 'subfamily': 'Hylecoetinae', 'genus': 'Elateroides', 'species': np.nan},
        'Dictenidia': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Nematocera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Tipuloidea', 'family': 'Tipulidae', 'subfamily': 'Ctenophorinae', 'genus': 'Dictenidia', 'species': np.nan},
        'Latridiidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Coleoptera', 'suborder': 'Polyphaga', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Cucujoidea', 'family': 'Latridiidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Forficulidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Dermaptera', 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': 'Forficulidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Scathophaga': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Muscoidea', 'family': 'Scathophagidae', 'subfamily': 'Scathophaginae', 'genus': 'Scathophaga', 'species': np.nan},
        'Suillia': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Brachycera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Sphaeroceroidea', 'family': 'Heleomyzidae', 'subfamily': 'Suilliinae', 'genus': 'Suillia', 'species': np.nan},
        'Coniopterygidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Neuroptera', 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': 'Coniopterygidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Ibalia leucospoides': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Hymenoptera', 'suborder': 'Apocrita', 'infraorder': 'Parasitica', 'custom': np.nan, 'superfamily': 'Cynipoidea', 'family': 'Ibaliidae', 'subfamily': np.nan, 'genus': 'Ibalia', 'species': 'Ibalia leucospoides'}
}



# Detect Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Initialize BioCLIP Base
bioclip = BaseClassifier(device=device)
bioclip_transform = bioclip.preprocess

# --- Helper Functions ---

def get_order_from_functional_group(class_name, ranks_dict):
    """Maps a Functional Group (Class Name) back to its biological Order."""
    if class_name in ranks_dict:
        order = ranks_dict[class_name].get('order')
        if pd.notna(order):
            return order
        if class_name in ['Opiliones', 'Araneae']:
            return class_name

    name_lower = str(class_name).lower()

    if 'diptera' in name_lower or 'flies' in name_lower or 'gnats' in name_lower or 'nematocera' in name_lower or 'brachycera' in name_lower:
        return 'Diptera'
    if 'hymenoptera' in name_lower or 'ants' in name_lower or 'bees' in name_lower or 'wasps' in name_lower or 'symphyta' in name_lower or 'parasitica' in name_lower:
        return 'Hymenoptera'
    if 'coleoptera' in name_lower or 'beetles' in name_lower:
        return 'Coleoptera'
    if 'mites' in name_lower:
        return 'Acari'
    if 'lepidoptera' in name_lower or 'moths' in name_lower or 'butterflies' in name_lower:
        return 'Lepidoptera'
    
    words = re.findall(r"\w+", str(class_name))
    for w in words:
        if w in ranks_dict:
            order = ranks_dict[w].get('order')
            if pd.notna(order):
                return order
            
    return 'Unassigned'

def batch_list(iterable, n=1):
    """Simple chunker for iterating lists in batches."""
    l = len(iterable)
    for ndx in range(0, l, n):
        yield iterable[ndx:min(ndx + n, l)]

# --- Custom Dataset Class ---
class CustomDataset(torch.utils.data.Dataset):
    def __init__(self, image_paths, targets, transform=None):
        self.image_paths = image_paths
        self.targets = targets
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.new('RGB', (224, 224))
        try:
            if os.path.exists(img_path):
                image = Image.open(img_path).convert('RGB')
            else:
                print(f"Warning: Image not found {img_path}")
        except Exception as e:
            print(f"Warning: Could not read image {img_path}. Error: {e}")

        if self.transform is not None:
            image = self.transform(image)
        
        return image, self.targets[idx]

# --- Data Preparation ---
metadata_path = os.path.join(DATA_NAME, METADATA_FILE)
if not os.path.exists(metadata_path):
    print(f"ERROR: Metadata file not found at '{metadata_path}'")
    sys.exit(1)

print(f"Loading metadata from {metadata_path}")
data = pd.read_csv(metadata_path)

class_names = sorted(data['class_name'].unique())
class_to_num = {name: i for i, name in enumerate(class_names)}
num_classes = len(class_names)
print(f"Found {num_classes} classes.")

data['filepath'] = data['filepath'].apply(lambda p: os.path.join(DATA_NAME, p))
X_paths = np.array(data['filepath'])
Y = np.array([class_to_num[name] for name in data['class_name']])
groups = np.array(data['original_image_id'])

# Shuffle
permutation = np.random.permutation(len(Y))
X_paths, Y, groups = X_paths[permutation], Y[permutation], groups[permutation]

# Splitting
print(f"\nSplitting data for fold {FOLD}/{NUM_FOLDS}...")
cv_splitter = StratifiedGroupKFold(n_splits=NUM_FOLDS, shuffle=True, random_state=SEED)
all_splits = list(cv_splitter.split(X_paths, Y, groups=groups))
train_idx, test_idx = all_splits[FOLD]

val_split_point = int(len(train_idx) * 0.9)
val_idx = train_idx[val_split_point:]
train_idx = train_idx[:val_split_point]

# Create Datasets
train_dataset = CustomDataset(X_paths[train_idx], Y[train_idx], transform=bioclip_transform)
val_dataset = CustomDataset(X_paths[val_idx], Y[val_idx], transform=bioclip_transform)
test_dataset = CustomDataset(X_paths[test_idx], Y[test_idx], transform=bioclip_transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

# --- Feature Extraction ---
def extract_embeddings(dataloader, model_wrapper, device):
    embeddings, labels = [], []
    print("Extracting features...")
    model_wrapper.model.eval()
    with torch.no_grad():
        for images, targets in tqdm(dataloader, unit="batch"):
            images = images.to(device)
            image_features = model_wrapper.model.encode_image(images)
            image_features /= image_features.norm(dim=-1, keepdim=True)
            embeddings.append(image_features.cpu().numpy())
            labels.append(targets.numpy())
    return np.concatenate(embeddings), np.concatenate(labels)

if not LOAD_EMBEDDINGS:
    print("\n1. Generating Training Embeddings...")
    X_train_features, y_train = extract_embeddings(train_loader, bioclip, device)
    print("\n2. Generating Val Embeddings...")
    X_val_features, y_val = extract_embeddings(val_loader, bioclip, device)
    print("\n3. Generating Test Embeddings...")
    X_test_features, y_test = extract_embeddings(test_loader, bioclip, device)
    
    # Save for later use if needed
    with open("X_train_fts.pkl", "wb") as f: pickle.dump(X_train_features, f)
    with open("y_train.pkl", "wb") as f: pickle.dump(y_train, f)
    with open("X_test_fts.pkl", "wb") as f: pickle.dump(X_test_features, f)
    with open("y_test.pkl", "wb") as f: pickle.dump(y_test, f)
else:
    print("Loading cached embeddings...")
    with open("X_train_fts.pkl", "rb") as f: X_train_features = pickle.load(f)
    with open("y_train.pkl", "rb") as f: y_train = pickle.load(f)
    with open("X_test_fts.pkl", "rb") as f: X_test_features = pickle.load(f)
    with open("y_test.pkl", "rb") as f: y_test = pickle.load(f)

# --- Train SVM ---
print("\n--- Training SVM on BioCLIP Embeddings ---")

# We use Standard Scaler + LinearSVC
# Note: For Top-K we need decision_function, so we keep the pipeline simple
if train_SVM: 
    model_pipe = sklearn.pipeline.make_pipeline(
        sklearn.preprocessing.StandardScaler(),
        sklearn.svm.LinearSVC(class_weight='balanced', dual='auto', random_state=SEED),
    )

    model_pipe.fit(X_train_features, y_train)

    # --- Evaluation: Fine-Grained (Class Level) ---
    print("\n" + "="*50)
    print(" CLASS-LEVEL EVALUATION (Fine-Grained)")
    print("="*50)

    # Get predictions and decision scores for Top-K
    svm_preds = model_pipe.predict(X_test_features)
    svm_scores = model_pipe.decision_function(X_test_features) # Shape: (n_samples, n_classes)

    # 1. Standard Metrics
    acc = accuracy_score(y_test, svm_preds)
    bal_acc = balanced_accuracy_score(y_test, svm_preds)
    print(f"Accuracy: {acc:.4f}")
    print(f"Balanced Accuracy: {bal_acc:.4f}")

    # 2. Classification Report
    print("\nClassification Report:")
    print(classification_report(y_test, svm_preds, target_names=class_names, labels=np.unique(y_test), digits=4))

    # 3. Top-K Accuracy
    # Scikit-learn LinearSVC decision_function: 
    # If n_classes > 2, returns (n_samples, n_classes). If binary, returns (n_samples,).
    if num_classes > 2:
        print("Top-K Accuracies:")
        for k in [1, 3, 5]:
            if k <= num_classes:
                # We calculate this manually using labels directly to avoid one-hot requirement of sklearn's top_k_accuracy_score input
                # Sort scores descending
                top_k_preds = np.argsort(svm_scores, axis=1)[:, -k:][:, ::-1]
                # Check if true label is in the top k columns
                correct_k = np.any(top_k_preds == y_test[:, None], axis=1)
                top_k_acc = np.mean(correct_k)
                print(f"  Top-{k}: {top_k_acc:.4f}")
    else:
        print("Skipping Top-K (Binary classification detected).")

    # 4. Confusion Matrix
    cm = confusion_matrix(y_test, svm_preds, labels=np.unique(y_test), normalize='true')
    plt.figure(figsize=(16, 12))
    sns.heatmap(cm, annot=True, cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names, annot_kws={'fontsize': 8}, fmt='.2f')
    plt.title(f'Fine-Grained Confusion Matrix (BioCLIP + SVM)')
    plt.xticks(rotation=90, fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    plt.savefig('confusion_matrix_fine_grained.png', dpi=150)
    plt.close()
    print("Saved fine-grained confusion matrix to 'confusion_matrix_fine_grained.png'")

    # --- Evaluation: Hierarchical (Order Level) ---
    print("\n" + "="*50)
    print(" HIERARCHICAL ORDER-LEVEL EVALUATION ")
    print("="*50)

    # 5. Rollback predictions to Order level
    pred_names = [class_names[i] for i in svm_preds]
    true_names = [class_names[i] for i in y_test]

    pred_orders = [get_order_from_functional_group(n, TAXONOMIC_RANKS) for n in pred_names]
    true_orders = [get_order_from_functional_group(n, TAXONOMIC_RANKS) for n in true_names]

    # Order Metrics
    order_acc = accuracy_score(true_orders, pred_orders)
    order_bal_acc = balanced_accuracy_score(true_orders, pred_orders)

    print(f"Order-Level Accuracy: {order_acc:.4f}")
    print(f"Order-Level Balanced Accuracy: {order_bal_acc:.4f}")

    print("\nOrder-Level Classification Report:")
    print(classification_report(true_orders, pred_orders, labels=np.unique(true_orders), digits=4))

    # Order Confusion Matrix
    cm_order = confusion_matrix(true_orders, pred_orders, labels=np.unique(true_orders), normalize='true')
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm_order, annot=True, cmap='Greens', fmt='.2f',
                xticklabels=np.unique(true_orders), yticklabels=np.unique(true_orders), annot_kws={'fontsize': 8})
    plt.title('Order-Level Confusion Matrix (BioCLIP + SVM)')
    plt.ylabel('True Order')
    plt.xlabel('Predicted Order')
    plt.tight_layout()
    plt.savefig('confusion_matrix_order_level.png', dpi=150)
    plt.close()
    print("Saved order-level confusion matrix to 'confusion_matrix_order_level.png'")

# 6. Evaluation: Zero-Shot Classification (BioCLIP Baseline)
if train_zero_shot:
    print("\n" + "="*50)
    print(" 3. ZERO-SHOT CLASSIFICATION (BIOCLIP BASELINE) ")
    print("="*50)

    print("Initializing Zero-Shot Classifier...")
    zs_classifier = CustomLabelsClassifier(class_names, device=device)

    # We need the full probability distribution to calculate Top-K and Order-level metrics.
    # Using 'create_batched_probabilities_for_images' is more efficient than 'predict' with k=None
    # as it returns a dictionary of tensors rather than a massive list of dictionaries.
    test_paths_list = X_paths[test_idx].tolist()
    print(f"Running Zero-Shot inference on {len(test_paths_list)} images...")

    # Get raw probabilities (Tensor)
    # CustomLabelsClassifier stores text embeddings in self.txt_embeddings
    probs_dict = zs_classifier.create_batched_probabilities_for_images(
        test_paths_list, 
        zs_classifier.txt_embeddings, 
        batch_size=BATCH_SIZE
    )

    # Align probabilities with the test set order (y_test)
    zs_probs_list = []
    # Note: dict keys are file paths because we passed strings
    for p in test_paths_list:
        zs_probs_list.append(probs_dict[p])
        
    # Shape: (N_samples, N_classes)
    zs_probs = torch.stack(zs_probs_list).to(device)
    y_test_tensor = torch.tensor(y_test).to(device)

    # --- A. Fine-Grained (Class Level) Zero-Shot Metrics ---
    print("\n--- Zero-Shot: Fine-Grained (Class Level) ---")

    # 1. Top-K Accuracy
    def torch_topk_accuracy(probs, targets, k_list):
        # probs: (N, C), targets: (N,)
        results = {}
        _, top_indices = torch.topk(probs, max(k_list), dim=1)
        for k in k_list:
            if k > probs.shape[1]:
                results[k] = 1.0
                continue
            # Check if target is in the first k predictions
            correct = top_indices[:, :k].eq(targets.view(-1, 1).expand_as(top_indices[:, :k]))
            acc = correct.float().sum() / targets.size(0)
            results[k] = acc.item()
        return results

    zs_class_topk = torch_topk_accuracy(zs_probs, y_test_tensor, k_list=[1, 3, 5])

    print(f"Accuracy (Top-1): {zs_class_topk[1]:.4f}")
    if num_classes > 2:
        print(f"Top-3 Accuracy:   {zs_class_topk[3]:.4f}")
        print(f"Top-5 Accuracy:   {zs_class_topk[5]:.4f}")

    # 2. Confusion Matrix & Report (Top-1)
    zs_preds_class = zs_probs.argmax(dim=1).cpu().numpy()
    zs_bal_acc = balanced_accuracy_score(y_test, zs_preds_class)
    print(f"Balanced Acc:     {zs_bal_acc:.4f}")

    print("\nZero-Shot Classification Report (Class Level):")
    print(classification_report(y_test, zs_preds_class, target_names=class_names, labels=np.unique(y_test), digits=4))

    cm_zs_class = confusion_matrix(y_test, zs_preds_class, labels=np.unique(y_test), normalize='true')
    plt.figure(figsize=(20, 16))
    sns.heatmap(cm_zs_class, annot=True, cmap='Purples', xticklabels=class_names, yticklabels=class_names, annot_kws={'fontsize': 8}, fmt='.2f')
    plt.title('Zero-Shot Confusion Matrix (Fine-Grained)')
    plt.tight_layout()
    plt.savefig('confusion_matrix_zs_fine_grained.png', dpi=150)
    plt.close()
    print("Saved 'confusion_matrix_zs_fine_grained.png'")

    # 6. Evaluation: Zero-Shot Classification (Order Level Only)
    print("\n" + "="*50)
    print(" 3. ZERO-SHOT CLASSIFICATION (ORDER LEVEL DIRECTLY) ")
    print("="*50)

    # 1. Prepare Order Labels
    # Identify unique orders from the metadata to use as our "Class Names"
    unique_orders = sorted(list(set([get_order_from_functional_group(c, TAXONOMIC_RANKS) for c in class_names])))
    print(f"Initializing Zero-Shot Classifier with {len(unique_orders)} Order labels: {unique_orders}")

    # Initialize Classifier with ORDER names directly
    zs_order_classifier = CustomLabelsClassifier(unique_orders, device=device)

    # 2. Prepare Ground Truth (Roll back test labels to Order indices)
    # Map the fine-grained ground truth (y_test) to Order indices
    order_to_idx = {o: i for i, o in enumerate(unique_orders)}
    true_order_names = [get_order_from_functional_group(class_names[i], TAXONOMIC_RANKS) for i in y_test]
    y_test_order_indices = np.array([order_to_idx[n] for n in true_order_names])

    # 3. Run Inference
    test_paths_list = X_paths[test_idx].tolist()
    print(f"Running Zero-Shot inference on {len(test_paths_list)} images...")

    # We use batching to get probabilities, then immediately take argmax
    probs_dict = zs_order_classifier.create_batched_probabilities_for_images(
        test_paths_list, 
        zs_order_classifier.txt_embeddings, 
        batch_size=BATCH_SIZE
    )

    # Stack probabilities in order of the test set
    zs_probs_list = [probs_dict[p] for p in test_paths_list]
    zs_probs = torch.stack(zs_probs_list).to(device) # Shape: (N_samples, N_Orders)

    # Get predictions (Index of the predicted Order)
    zs_preds_order = zs_probs.argmax(dim=1).cpu().numpy()

    # 4. Metrics
    # Balanced Accuracy
    zs_order_bal_acc = balanced_accuracy_score(y_test_order_indices, zs_preds_order)
    print(f"Order-Level Balanced Accuracy: {zs_order_bal_acc:.4f}\n")

    # Classification Report
    print("Zero-Shot Classification Report (Order Level):")
    print(classification_report(y_test_order_indices, zs_preds_order, target_names=unique_orders, labels=np.unique(y_test_order_indices), digits=4))

    # Confusion Matrix
    cm_zs_order = confusion_matrix(y_test_order_indices, zs_preds_order, labels=np.unique(y_test_order_indices), normalize='true')

    plt.figure(figsize=(12, 10))
    sns.heatmap(cm_zs_order, annot=True, cmap='Oranges', fmt='.2f', 
                xticklabels=unique_orders, yticklabels=unique_orders, annot_kws={'fontsize': 8})
    plt.xlabel("Predicted Order")
    plt.ylabel("True Order")
    plt.title('Zero-Shot Confusion Matrix (Order-Level Direct)')
    plt.tight_layout()
    plt.savefig('confusion_matrix_zs_order_level_direct.png', dpi=150)
    plt.close()
    print("Saved 'confusion_matrix_zs_order_level_direct.png'")

    print("="*50)

# --- Helper for SimpleShot ---
def l2_normalize(features):
    """L2-normalize a batch of features (numpy)."""
    # Add epsilon to avoid division by zero
    norms = np.linalg.norm(features, ord=2, axis=1, keepdims=True) + 1e-10
    return features / norms

class SimpleShot(object):
    def __init__(self, device):
        self.device = device
        self.x_mean = None
        self.centroids = None
        self.clf = None

    def mean_normalize(self, x):
        # Subtract training mean, then L2 normalize
        return l2_normalize(x - self.x_mean)
        
    def fit(self, features, labels):
        # features: numpy array (N, D)
        # labels: numpy array (N,)
        
        # 1. Calculate global mean of training features
        self.x_mean = features.mean(axis=0, keepdims=True)
        
        # 2. Center and Normalize
        x_norm = self.mean_normalize(features)

        # 3. Calculate Centroids using NearestCentroid
        # This computes the mean of each class in the transformed space
        from sklearn.neighbors import NearestCentroid
        self.clf = NearestCentroid()
        self.clf.fit(x_norm, labels)
        
        # Store centroids as tensor on device for fast inference
        self.centroids = torch.from_numpy(self.clf.centroids_).type(torch.float32).to(self.device)

    def get_distances(self, features):
        """Returns distance matrix (N_samples, N_classes)"""
        if self.x_mean is None:
            raise ValueError("Call fit() before predict().")
            
        # 1. Center and Normalize test features
        x_norm = self.mean_normalize(features)
        
        # 2. Convert to tensor
        x_test_tensor = torch.from_numpy(x_norm).type(torch.float32).to(self.device)
        
        # 3. Compute Euclidean distance to all centroids
        # Shape: (N_test, 1, D) - (N_classes, D) -> (N_test, N_classes, D) --norm--> (N_test, N_classes)
        # Using vector_norm is efficient
        distances = torch.linalg.vector_norm(x_test_tensor[:, None, :] - self.centroids[None, :, :], ord=2, dim=2)
        return distances

    def predict(self, features):
        dists = self.get_distances(features)
        # Closest centroid is the prediction
        preds = torch.argmin(dists, dim=1)
        return preds.cpu().numpy()

# -------------------------------------------------------------------------
# 7. Evaluation: SimpleShot
# -------------------------------------------------------------------------
if train_simple_shot:
    print("\n" + "="*50)
    print(" 4. SIMPLE-SHOT EVALUATION ")
    print("="*50)

    # Initialize and Train
    print("Training SimpleShot (Centering + L2 + Nearest Centroid)...")
    simple_shot = SimpleShot(device)
    # Note: We use the pre-extracted features X_train_fts, X_test_fts
    simple_shot.fit(X_train_features, y_train)

    # Inference (Get distances for Top-K)
    print("Running SimpleShot inference...")
    ss_dists = simple_shot.get_distances(X_test_features) # Shape: (N_test, N_classes)
    ss_preds = torch.argmin(ss_dists, dim=1).cpu().numpy()

    # --- A. Fine-Grained (Class Level) Metrics ---
    print("\n--- SimpleShot: Fine-Grained (Class Level) ---")

    # 1. Calculate Standard Metrics
    ss_acc = accuracy_score(y_test, ss_preds)
    ss_bal_acc = balanced_accuracy_score(y_test, ss_preds)
    print(f"Balanced Accuracy: {ss_bal_acc:.4f}")

    # 2. Calculate Top-K Accuracy
    # Since 'score' usually implies higher is better, but 'distance' means lower is better,
    # we use largest=False for torch.topk on distances.
    def calc_distance_topk(distances, targets, k_list):
        results = {}
        # Get indices of k smallest distances
        _, top_indices = torch.topk(distances, max(k_list), dim=1, largest=False)
        targets_tensor = torch.tensor(targets).to(distances.device)
        
        for k in k_list:
            if k > distances.shape[1]:
                results[k] = 1.0
                continue
            hits = top_indices[:, :k].eq(targets_tensor.view(-1, 1).expand_as(top_indices[:, :k]))
            results[k] = hits.float().sum().item() / targets.shape[0]
        return results

    if num_classes > 1:
        ss_topk = calc_distance_topk(ss_dists, y_test, k_list=[1, 3, 5])
        print(f"Accuracy (Top-1):  {ss_topk[1]:.4f}")
        if num_classes > 2:
            print(f"Top-3 Accuracy:    {ss_topk[3]:.4f}")
            print(f"Top-5 Accuracy:    {ss_topk[5]:.4f}")
    else:
        print("Top-K skipped (Binary classification).")
        ss_topk = {1: ss_acc, 3: ss_acc, 5: ss_acc}

    # 3. Report & Confusion Matrix
    print("\nSimpleShot Classification Report (Class Level):")
    print(classification_report(y_test, ss_preds, target_names=class_names, labels=np.unique(y_test), digits=4))

    cm_ss = confusion_matrix(y_test, ss_preds, normalize='true')
    plt.figure(figsize=(20, 16))
    sns.heatmap(cm_ss, annot=True, cmap='Blues', xticklabels=class_names, yticklabels=class_names, fmt=".2f", annot_kws={'fontsize': 8})
    plt.title('SimpleShot Confusion Matrix (Fine-Grained)')
    plt.tight_layout()
    plt.savefig('confusion_matrix_simpleshot_fine_grained.png', dpi=150)
    plt.close()
    print("Saved 'confusion_matrix_simpleshot_fine_grained.png'")

    # --- B. Hierarchical (Order Level) Metrics ---
    print("\n--- SimpleShot: Hierarchical (Order Level) ---")

    # Rollback predictions to Order
    ss_pred_names = [class_names[i] for i in ss_preds]
    ss_pred_orders = [get_order_from_functional_group(n, TAXONOMIC_RANKS) for n in ss_pred_names]

    # (We reuse true_orders/unique_orders from previous sections if available, else recompute)
    ss_true_names = [class_names[i] for i in y_test]
    ss_true_orders = [get_order_from_functional_group(n, TAXONOMIC_RANKS) for n in ss_true_names]
    ss_unique_orders = sorted(list(set(ss_true_orders) | set(ss_pred_orders)))

    # Metrics
    ss_order_acc = accuracy_score(ss_true_orders, ss_pred_orders)
    ss_order_bal_acc = balanced_accuracy_score(ss_true_orders, ss_pred_orders)

    print(f"Order-Level Accuracy:          {ss_order_acc:.4f}")
    print(f"Order-Level Balanced Accuracy: {ss_order_bal_acc:.4f}")

    print("\nSimpleShot Classification Report (Order Level):")
    print(classification_report(ss_true_orders, ss_pred_orders, labels=np.unique(ss_true_orders), digits=4))

    # Confusion Matrix
    cm_ss_order = confusion_matrix(ss_true_orders, ss_pred_orders, labels=np.unique(ss_true_orders), normalize='true')
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm_ss_order, annot=True, cmap='Greens', fmt='.2f', 
                xticklabels=ss_unique_orders, yticklabels=ss_unique_orders, annot_kws={'fontsize': 8})
    plt.xlabel("Predicted Order")
    plt.ylabel("True Order")
    plt.title('SimpleShot Confusion Matrix (Order-Level)')
    plt.tight_layout()
    plt.savefig('confusion_matrix_simpleshot_order_level.png', dpi=150)
    plt.close()
    print("Saved 'confusion_matrix_simpleshot_order_level.png'")
