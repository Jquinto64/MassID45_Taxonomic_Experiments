# inference.py

from __future__ import print_function
from __future__ import division
import torch
import torchvision.models as models
import os
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import classification_report, confusion_matrix, balanced_accuracy_score, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from tqdm import tqdm
import pandas as pd
import numpy as np
import cv2
import torch.nn as nn
from torchvision import transforms
import sys
import argparse
from collections import OrderedDict
import math
import timm
from functools import partial
import torch.nn.functional as F
import re

# --- Global Settings ---
np.random.seed(42)
torch.manual_seed(42)
num_folds = 10

# Truncated for brevity as requested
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

TAXONOMIC_RANKS = {
        'Insecta': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': np.nan, 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Nematocera': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Nematocera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Chironomidae': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': 'Insecta', 'order': 'Diptera', 'suborder': 'Nematocera', 'infraorder': np.nan, 'custom': np.nan, 'superfamily': 'Chironomoidea', 'family': 'Chironomidae', 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
        'Hexapoda': {'phylum': 'Arthropoda', 'subphylum': 'Hexapoda', 'class': np.nan, 'order': np.nan, 'suborder': np.nan, 'infraorder': np.nan, 'custom': np.nan, 'superfamily': np.nan, 'family': np.nan, 'subfamily': np.nan, 'genus': np.nan, 'species': np.nan},
}
def get_order_from_functional_group(class_name, ranks_dict):
    """
    Maps a Functional Group (Class Name) back to its biological Order.
    """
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
    
    words = re.findall(r"\w+", class_name)
    for w in words:
        if w in ranks_dict:
            order = ranks_dict[w].get('order')
            if pd.notna(order):
                return order
            
    return 'Unassigned'

# --- Scale Aware Components ---

class PhysicalPositionalEncoding(nn.Module):
    def __init__(self, embed_dim, temperature=10000):
        super().__init__()
        self.embed_dim = embed_dim
        self.temperature = temperature

    def forward(self, coordinates):
        half_dim = self.embed_dim // 2
        div_term = torch.exp(torch.arange(0, half_dim, 2).float() * (-math.log(self.temperature) / half_dim))
        div_term = div_term.to(coordinates.device)
        y, x = coordinates[..., 0], coordinates[..., 1]
        pe_y = torch.zeros(y.shape[0], y.shape[1], half_dim, device=y.device)
        pe_y[..., 0::2] = torch.sin(y.unsqueeze(-1) * div_term); pe_y[..., 1::2] = torch.cos(y.unsqueeze(-1) * div_term)
        pe_x = torch.zeros(x.shape[0], x.shape[1], half_dim, device=x.device)
        pe_x[..., 0::2] = torch.sin(x.unsqueeze(-1) * div_term); pe_x[..., 1::2] = torch.cos(x.unsqueeze(-1) * div_term)
        return torch.cat([pe_y, pe_x], dim=-1)

class ScaleAwareViT(nn.Module):
    def __init__(self, model_name='vit_base_patch16_224', num_classes=10, pretrained=False):
        super().__init__()
        self.backbone = timm.create_model(model_name, pretrained=False, num_classes=num_classes)
        self.backbone.pos_embed = None
        self.embed_dim = self.backbone.embed_dim
        self.patch_size = self.backbone.patch_embed.patch_size[0]
        self.physical_pe = PhysicalPositionalEncoding(self.embed_dim)

    def forward(self, x, original_sizes):
        B, C, H, W = x.shape
        x = self.backbone.patch_embed(x)
        grid_h, grid_w = H // self.patch_size, W // self.patch_size
        y_coords = torch.linspace(0, 1, grid_h, device=x.device)
        x_coords = torch.linspace(0, 1, grid_w, device=x.device)
        mesh_y, mesh_x = torch.meshgrid(y_coords, x_coords, indexing='ij')
        grid = torch.stack((mesh_y.flatten(), mesh_x.flatten()), dim=1)
        grid = grid.unsqueeze(0).expand(B, -1, -1).clone()
        scale_h = original_sizes[:, 0].view(B, 1)
        scale_w = original_sizes[:, 1].view(B, 1)
        grid[..., 0] = grid[..., 0] * scale_h
        grid[..., 1] = grid[..., 1] * scale_w
        x = x + self.physical_pe(grid)
        cls_token = self.backbone.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_token, x), dim=1)
        x = self.backbone.pos_drop(x)
        x = self.backbone.blocks(x)
        x = self.backbone.norm(x)
        return self.backbone.head(x[:, 0])

# --- Helper Functions ---

class GlobalAvgPool2d(nn.Module):
    def forward (self, x): return torch.mean(x.view(x.size(0), x.size(1), -1), dim=2)

class LayerNorm2d(nn.LayerNorm):
    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        x = x.permute(0, 3, 1, 2)
        return x

def calc_accuracy(output, target, topk=(1,)):
    """Computes the accuracy over the k top predictions for the specified values of k"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res

def initialize_model(arch, num_classes, use_scale_aware=False):
    model_ft = None
    if arch == "vit_b16":
        if use_scale_aware:
            print("Initializing ScaleAwareViT...")
            model_ft = ScaleAwareViT(num_classes=num_classes, pretrained=False)
        else:
            print("Initializing Standard ViT-Base...")
            model_ft = timm.create_model('vit_base_patch16_224', pretrained=False, num_classes=num_classes)
            
    elif arch == "resnet":
        model_ft = models.resnet101(weights=None)
        num_ftrs = model_ft.fc.in_features
        model_ft.fc = nn.Linear(num_ftrs, num_classes)
    elif arch == "mobilenet":
        model_ft = models.mobilenet_v2(weights=None)
        num_ftrs = model_ft.classifier[1].in_features
    elif arch == "densenet":
        model_ft = models.densenet201(weights=None)
        num_ftrs = model_ft.classifier.in_features
    elif arch == "convnext":
        model_ft = models.convnext_base(weights=None)
        num_ftrs = model_ft.classifier[-1].in_features
        model_ft.classifier[-1] = nn.Linear(num_ftrs, num_classes)
    else:
        print(f"Unknown model name {arch}")
        quit()
    
    if arch not in ["convnext", "vit_b16"]:
        model_ft.classifier = nn.Sequential(
            GlobalAvgPool2d(),
            nn.Linear(num_ftrs, 1024), nn.ReLU(),
            nn.Linear(1024, 1024), nn.ReLU(),
            nn.Linear(1024, 512), nn.ReLU(),
            nn.Linear(512, num_classes))
    elif arch == "convnext":
        norm_layer = partial(LayerNorm2d, eps=1e-6)
        model_ft.classifier = nn.Sequential(
            norm_layer((1024,)),
            nn.Flatten(start_dim=1, end_dim=-1),
            nn.Linear(num_ftrs, num_classes, bias=True)
        )
    return model_ft

# --- Transforms & Dataset ---

class Letterbox:
    def __init__(self, new_size, fill_color=255):
        self.new_size = new_size
        self.fill_color = fill_color
    def __call__(self, img):
        img = np.array(img)
        h, w = img.shape[:2]
        scale = self.new_size / max(h, w)
        new_w, new_h = int(w * scale), int(h * scale)
        resized_img = cv2.resize(img, (new_w, new_h))
        canvas = np.full((self.new_size, self.new_size, 3), self.fill_color, dtype=np.uint8)
        pad_x = (self.new_size - new_w) // 2
        pad_y = (self.new_size - new_h) // 2
        canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized_img
        return Image.fromarray(canvas)

class CustomDataset(torch.utils.data.Dataset):
    def __init__(self, image_paths, targets, transform, crop_size):
        self.image_paths = image_paths
        self.targets = targets
        self.transform = transform
        self.crop_size = crop_size
    def __len__(self): 
        return len(self.image_paths)
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        try:
            image = Image.open(img_path).convert('RGB')
            w, h = image.size
            original_size = torch.tensor([h, w], dtype=torch.float32)
        except: 
            return torch.randn(3, self.crop_size, self.crop_size), torch.tensor(0), torch.tensor([self.crop_size, self.crop_size])
        image = self.transform(image)
        return image, self.targets[idx], original_size

# --- Main Inference Logic ---

def main(data_name, split, arch, model_path, batch_size, fold, use_scale_aware, crop_size):

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Load Metadata
    metadata_path = os.path.join(data_name, 'metadata.csv')
    if not os.path.exists(metadata_path):
        print(f"ERROR: Metadata file not found at '{metadata_path}'")
        sys.exit(1)
    data = pd.read_csv(metadata_path)
    class_names = sorted(data['class_name'].unique())
    class_to_num = {name: i for i, name in enumerate(class_names)}
    num_classes = len(class_names)
    print(f"Found {num_classes} classes.")

    # 2. Recreate Split
    data['filepath'] = data['filepath'].apply(lambda p: os.path.join(data_name, p))
    X_paths = np.array(data['filepath'])
    Y = np.array([class_to_num[name] for name in data['class_name']])
    groups = np.array(data['original_image_id'])
    
    permutation = np.random.permutation(len(Y))
    X_paths, Y, groups = X_paths[permutation], Y[permutation], groups[permutation]
    cv_splitter = StratifiedGroupKFold(n_splits=num_folds, shuffle=True, random_state=42)
    all_splits = list(cv_splitter.split(X_paths, Y, groups=groups))
    train_idx, test_idx = all_splits[fold]
    print(f"Found {len(test_idx)} samples in the test set for fold {fold}.")

    val_split_point = int(len(train_idx) * 0.9)
    val_idx = train_idx[val_split_point:]
    train_idx = train_idx[:val_split_point]

    data_transforms = transforms.Compose([
        Letterbox(crop_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    # 3. Create Dataset/Loader
    if split == "test":
        eval_dataset = CustomDataset(X_paths[test_idx], Y[test_idx], transform=data_transforms, crop_size=crop_size)
    elif split == "validation":
        eval_dataset = CustomDataset(X_paths[val_idx], Y[val_idx], transform=data_transforms, crop_size=crop_size)
    
    eval_dataloader = torch.utils.data.DataLoader(eval_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    # 4. Initialize & Load Model
    print(f"Initializing architecture: {arch} (ScaleAware={use_scale_aware})")
    model = initialize_model(arch, num_classes, use_scale_aware)
    print(f"Loading weights: {model_path}")
    state_dict = torch.load(model_path, map_location=device)
    
    # Clean keys (if using scale aware ViT)
    if list(state_dict.keys())[0].startswith('module.'):
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            new_state_dict[k[7:]] = v
        model.load_state_dict(new_state_dict)
    else:
        model.load_state_dict(state_dict)
        
    model.to(device)
    model.eval()

    # 5. Run Inference
    all_preds = []
    all_labels = []
    all_outputs = [] # To store logits for Top-K calculation

    with torch.no_grad():
        for batch_data in tqdm(eval_dataloader, desc="Inference"):
            # Unpack tuple
            inputs, labels, original_sizes = batch_data
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            # --- BRANCHING LOGIC ---
            if arch == "vit_b16" and use_scale_aware:
                original_sizes = original_sizes.to(device)
                outputs = model(inputs, original_sizes)
            else:
                outputs = model(inputs)

            # Store logits (on CPU to save GPU memory)
            all_outputs.append(outputs.cpu())
            
            # Store standard predictions
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # 6. Metrics & Plotting (ORIGINAL CLASS LEVEL)
    print("\n" + "="*50)
    print(" CLASS-LEVEL EVALUATION ")
    print("="*50 + "\n")
    
    # --- ADDED: TOP-K ACCURACY CALCULATION ---
    all_outputs_tensor = torch.cat(all_outputs, dim=0)
    all_labels_tensor = torch.tensor(all_labels)
    
    # Determine valid Ks based on number of classes
    desired_k = [1, 3, 5]
    valid_k = [k for k in desired_k if k <= num_classes]
    
    if len(valid_k) > 0:
        topk_accuracies = calc_accuracy(all_outputs_tensor, all_labels_tensor, topk=tuple(valid_k))
        print("Top-K Accuracy:")
        for k, acc in zip(valid_k, topk_accuracies):
            print(f"  Top-{k} Accuracy: {acc.item():.2f}%")
        print("")
    else:
        print(f"Skipping Top-K calculation (Num classes {num_classes} < Top-{min(desired_k)})\n")
    # -------------------------------------------

    bal_acc = balanced_accuracy_score(all_labels, all_preds)
    print(f"Balanced Accuracy: {bal_acc:.4f}\n")
    print(classification_report(all_labels, all_preds, target_names=class_names, labels=np.unique(all_labels), digits=4))

    cm = confusion_matrix(all_labels, all_preds, labels=np.unique(all_labels), normalize='true')
    plt.figure(figsize=(16, 12))
    sns.heatmap(cm, annot=True, cmap='Blues', xticklabels=[class_names[i] for i in np.unique(all_labels)], yticklabels=[class_names[i] for i in np.unique(all_labels)],  annot_kws={'fontsize': 8}, fmt='.2f')
    plt.title(f'Confusion Matrix - {os.path.basename(model_path)}')
    plot_path = os.path.splitext(model_path)[0] + '_confusion_matrix.png'
    plt.savefig(plot_path, bbox_inches='tight')
    plt.close() # Close plot to avoid memory issues
    print(f"Confusion matrix saved to: {plot_path}")

    # 7. Metrics & Plotting (NEW ORDER LEVEL)
    print("\n" + "="*50)
    print(" HIERARCHICAL ORDER-LEVEL EVALUATION ")
    print("="*50 + "\n")

    # Map predicted and true indices to class names
    pred_class_names = [class_names[i] for i in all_preds]
    true_class_names = [class_names[i] for i in all_labels]

    # Map class names to Orders
    pred_orders = [get_order_from_functional_group(c, TAXONOMIC_RANKS) for c in pred_class_names]
    true_orders = [get_order_from_functional_group(c, TAXONOMIC_RANKS) for c in true_class_names]

    # Calculate Metrics
    order_acc = accuracy_score(true_orders, pred_orders)
    order_bal_acc = balanced_accuracy_score(true_orders, pred_orders)

    print(f"Order-Level Accuracy: {order_acc:.4f}")
    print(f"Order-Level Balanced Accuracy: {order_bal_acc:.4f}\n")

    print("Order-Level Classification Report:")
    print(classification_report(true_orders, pred_orders, labels=np.unique(true_orders), digits=4))

    # Confusion Matrix (Order Level)
    cm_order = confusion_matrix(true_orders, pred_orders, labels=np.unique(true_orders), normalize='true')
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm_order, annot=True, cmap='Greens', xticklabels=np.unique(true_orders), yticklabels=np.unique(true_orders), annot_kws={'fontsize': 10}, fmt='.2f')
    plt.ylabel('True Order')
    plt.xlabel('Predicted Order')
    plt.title(f'Order-Level Confusion Matrix - {os.path.basename(model_path)}')
    
    plot_path_order = os.path.splitext(model_path)[0] + '_confusion_matrix_ORDER_LEVEL.png'
    plt.savefig(plot_path_order, bbox_inches='tight')
    plt.close()
    print(f"Order-level confusion matrix saved to: {plot_path_order}")
    print("="*50 + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_name", required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--arch", required=True, choices=["resnet", "mobilenet", "densenet", "convnext", "vit_b16"])
    parser.add_argument("--batch_size", default=32, type=int)
    parser.add_argument("--fold", default=0, type=int)
    parser.add_argument("--use_scale_aware", action='store_true', help="Use scale-aware positional embeddings")
    parser.add_argument("--split", default="val", required=True, choices=["validation", "test"])
    parser.add_argument("--crop_size", required=True, type=int)
    args = parser.parse_args()
    main(args.data_name, args.split, args.arch, args.model_path, args.batch_size, args.fold, args.use_scale_aware, args.crop_size)