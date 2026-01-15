#!/usr/bin/env python3
""" ImageNet Validation Script - Adapted for Custom Insect Dataset
    Includes Hierarchical Order-Level Evaluation.
"""
import argparse
import csv
import glob
import json
import logging
import os
import time
import sys
import re
from collections import OrderedDict
from contextlib import suppress
from functools import partial

import torch
import torch.nn as nn
import torch.nn.parallel

# --- Custom Imports ---
import pandas as pd
import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix, accuracy_score, top_k_accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
# ----------------------

from timm.data import create_loader, resolve_data_config
from timm.layers import apply_test_time_pool, set_fast_norm
from timm.models import create_model, load_checkpoint, is_model, list_models
from timm.utils import accuracy, AverageMeter, natural_key, setup_default_logging, set_jit_fuser, \
    decay_batch_step, check_batch_size_retry, ParseKwargs, reparameterize_model

try:
    from apex import amp
    has_apex = True
except ImportError:
    has_apex = False

try:
    from functorch.compile import memory_efficient_fusion
    has_functorch = True
except ImportError as e:
    has_functorch = False

has_compile = hasattr(torch, 'compile')

_logger = logging.getLogger('validate')

# ==============================================================================
# TAXONOMY DEFINITIONS
# ==============================================================================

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

def get_order_from_functional_group(class_name, ranks_dict):
    """
    Maps a Functional Group (Class Name) back to its biological Order.
    This handles both specific taxonomic keys and the composite labels created
    by the assignment function (e.g., "House flies (superfamilies...)").
    """
    # 1. Direct lookup (e.g., if the class is "Lepidoptera" or "Staphylinidae")
    if class_name in ranks_dict:
        order = ranks_dict[class_name].get('order')
        if pd.notna(order):
            return order
        # Fallback for Arachnida subclasses that act as orders in this context
        if class_name in ['Opiliones', 'Araneae']:
            return class_name

    name_lower = str(class_name).lower()

    # 2. Keyword matching for composite Functional Groups
    if 'diptera' in name_lower or 'flies' in name_lower or 'gnats' in name_lower or 'nematocera' in name_lower or 'brachycera' in name_lower:
        return 'Diptera'
    if 'hymenoptera' in name_lower or 'ants' in name_lower or 'bees' in name_lower or 'wasps' in name_lower or 'symphyta' in name_lower or 'parasitica' in name_lower:
        return 'Hymenoptera'
    if 'coleoptera' in name_lower or 'beetles' in name_lower:
        return 'Coleoptera'
    # Mites are defined as Sarcoptiformes + Mesostigmata (subclasses of Arachnida), usually treated as a group "Acari"
    if 'mites' in name_lower:
        return 'Acari'
    
    # 3. Substring lookup: Check if any word in the class name is a key in the dictionary
    # e.g., "Crane flies (families; Tipulidae + Limoniidae)" -> 'Tipulidae' is in dict -> Order: Diptera
    words = re.findall(r"\w+", class_name)
    for w in words:
        if w in ranks_dict:
            order = ranks_dict[w].get('order')
            if pd.notna(order):
                return order
            
    return 'Unassigned'

# ==============================================================================

# --- Custom Dataset Class (Same as fixed training script) ---
class CustomDataset(torch.utils.data.Dataset):
    def __init__(self, image_paths, targets, transform=None):
        self.image_paths = image_paths
        self.targets = targets
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Warning: Could not read image {img_path}. Returning dummy data. Error: {e}")
            image = Image.new('RGB', (16, 16))
            if self.transform is not None:
                image = self.transform(image)
            return image, torch.tensor(0)

        if self.transform is not None:
            image = self.transform(image)
        
        return image, self.targets[idx]
# ----------------------------

parser = argparse.ArgumentParser(description='PyTorch ImageNet Validation')
parser.add_argument('data', nargs='?', metavar='DIR', const=None,
                    help='path to dataset')
parser.add_argument('--data-dir', metavar='DIR',
                    help='path to dataset (root dir)')
parser.add_argument('--dataset', metavar='NAME', default='',
                    help='dataset type + name ("<type>/<name>") (default: ImageFolder or ImageTar if empty)')
parser.add_argument('--split', metavar='NAME', default='validation',
                    help='dataset split (default: validation). Options: validation, test')

# Fold arguments to match training
parser.add_argument('--fold', type=int, default=0, help='Fold index used in training (default: 0)')
parser.add_argument('--num-folds', type=int, default=10, help='Total number of folds used in training (default: 10)')
parser.add_argument('--seed', type=int, default=42, help='Random seed used in training splitting (default: 42)')


parser.add_argument('--model', '-m', metavar='NAME', default='dpn92',
                    help='model architecture (default: dpn92)')
parser.add_argument('-j', '--workers', default=4, type=int, metavar='N',
                    help='number of data loading workers (default: 4)')
parser.add_argument('-b', '--batch-size', default=256, type=int,
                    metavar='N', help='mini-batch size (default: 256)')
parser.add_argument('--img-size', default=None, type=int,
                    metavar='N', help='Input image dimension, uses model default if empty')
parser.add_argument('--in-chans', type=int, default=None, metavar='N',
                    help='Image input channels (default: None => 3)')
parser.add_argument('--input-size', default=None, nargs=3, type=int, metavar='N',
                    help='Input all image dimensions (d h w, e.g. --input-size 3 224 224), uses model default if empty')
parser.add_argument('--use-train-size', action='store_true', default=False,
                    help='force use of train input size, even when test size is specified in pretrained cfg')
parser.add_argument('--crop-pct', default=None, type=float,
                    metavar='N', help='Input image center crop pct')
parser.add_argument('--crop-mode', default=None, type=str,
                    metavar='N', help='Input image crop mode (squash, border, center). Model default if None.')
parser.add_argument('--crop-border-pixels', type=int, default=None,
                    help='Crop pixels from image border.')
parser.add_argument('--mean', type=float, nargs='+', default=None, metavar='MEAN',
                    help='Override mean pixel value of dataset')
parser.add_argument('--std', type=float,  nargs='+', default=None, metavar='STD',
                    help='Override std deviation of of dataset')
parser.add_argument('--interpolation', default='', type=str, metavar='NAME',
                    help='Image resize interpolation type (overrides model)')
parser.add_argument('--num-classes', type=int, default=None,
                    help='Number classes in dataset')
parser.add_argument('--gp', default=None, type=str, metavar='POOL',
                    help='Global pool type, one of (fast, avg, max, avgmax, avgmaxc). Model default if None.')
parser.add_argument('--log-freq', default=10, type=int,
                    metavar='N', help='batch logging frequency (default: 10)')
parser.add_argument('--checkpoint', default='', type=str, metavar='PATH',
                    help='path to latest checkpoint (default: none)')
parser.add_argument('--num-gpu', type=int, default=1,
                    help='Number of GPUS to use')
parser.add_argument('--test-pool', dest='test_pool', action='store_true',
                    help='enable test time pool')
parser.add_argument('--no-prefetcher', action='store_true', default=False,
                    help='disable fast prefetcher')
parser.add_argument('--pin-mem', action='store_true', default=False,
                    help='Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.')
parser.add_argument('--channels-last', action='store_true', default=False,
                    help='Use channels_last memory layout')
parser.add_argument('--device', default='cuda', type=str,
                    help="Device (accelerator) to use.")
parser.add_argument('--amp', action='store_true', default=False,
                    help='use NVIDIA Apex AMP or Native AMP for mixed precision training')
parser.add_argument('--amp-dtype', default='float16', type=str,
                    help='lower precision AMP dtype (default: float16)')
parser.add_argument('--amp-impl', default='native', type=str,
                    help='AMP impl to use, "native" or "apex" (default: native)')
parser.add_argument('--model-dtype', default=None, type=str,
                   help='Model dtype override (non-AMP) (default: float32)')
parser.add_argument('--use-ema', dest='use_ema', action='store_true',
                    help='use ema version of weights if present')
parser.add_argument('--fuser', default='', type=str,
                    help="Select jit fuser. One of ('', 'te', 'old', 'nvfuser')")
parser.add_argument('--fast-norm', default=False, action='store_true',
                    help='enable experimental fast-norm')
parser.add_argument('--reparam', default=False, action='store_true',
                    help='Reparameterize model')
parser.add_argument('--model-kwargs', nargs='*', default={}, action=ParseKwargs)
parser.add_argument('--torchcompile-mode', type=str, default=None,
                    help="torch.compile mode (default: None).")

scripting_group = parser.add_mutually_exclusive_group()
scripting_group.add_argument('--torchscript', default=False, action='store_true',
                             help='torch.jit.script the full model')
scripting_group.add_argument('--torchcompile', nargs='?', type=str, default=None, const='inductor',
                             help="Enable compilation w/ specified backend (default: inductor).")
scripting_group.add_argument('--aot-autograd', default=False, action='store_true',
                             help="Enable AOT Autograd support.")

parser.add_argument('--results-file', default='', type=str, metavar='FILENAME',
                    help='Output csv file for validation results (summary)')
parser.add_argument('--results-format', default='csv', type=str,
                    help='Format for results file one of (csv, json) (default: csv).')
parser.add_argument('--retry', default=False, action='store_true',
                    help='Enable batch size decay & retry for single model validation')

# NaFlex loader arguments
parser.add_argument('--naflex-loader', action='store_true', default=False,
                   help='Use NaFlex loader (Requires NaFlex compatible model)')
parser.add_argument('--naflex-max-seq-len', type=int, default=576,
                   help='Fixed maximum sequence length for NaFlex loader (validation)')


def validate(args):
    # might as well try to validate something
    args.prefetcher = not args.no_prefetcher

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    device = torch.device(args.device)

    model_dtype = None
    if args.model_dtype:
        assert args.model_dtype in ('float32', 'float16', 'bfloat16')
        model_dtype = getattr(torch, args.model_dtype)

    # resolve AMP arguments based on PyTorch / Apex availability
    use_amp = None
    amp_autocast = suppress
    if args.amp:
        assert model_dtype is None or model_dtype == torch.float32, 'float32 model dtype must be used with AMP'
        if args.amp_impl == 'apex':
            assert has_apex, 'AMP impl specified as APEX but APEX is not installed.'
            assert args.amp_dtype == 'float16'
            use_amp = 'apex'
            _logger.info('Validating in mixed precision with NVIDIA APEX AMP.')
        else:
            assert args.amp_dtype in ('float16', 'bfloat16')
            use_amp = 'native'
            amp_dtype = torch.bfloat16 if args.amp_dtype == 'bfloat16' else torch.float16
            amp_autocast = partial(torch.autocast, device_type=device.type, dtype=amp_dtype)
            _logger.info('Validating in mixed precision with native PyTorch AMP.')
    else:
        _logger.info(f'Validating in {model_dtype or torch.float32}. AMP not enabled.')

    if args.fuser:
        set_jit_fuser(args.fuser)

    if args.fast_norm:
        set_fast_norm()
    
    # --- LOAD METADATA AND DETERMINE CLASSES ---
    if args.data and not args.data_dir:
        args.data_dir = args.data
    
    metadata_path = os.path.join(args.data_dir, 'metadata.csv')
    if not os.path.exists(metadata_path):
        _logger.error(f"ERROR: Metadata file not found at '{metadata_path}'")
        sys.exit(1)

    _logger.info(f"Loading metadata from {metadata_path}")
    data = pd.read_csv(metadata_path)

    class_names = sorted(data['class_name'].unique())
    class_to_num = {name: i for i, name in enumerate(class_names)}
    args.num_classes = len(class_names)
    _logger.info(f"Found {args.num_classes} classes.")
    # -------------------------------------------

    # create model
    in_chans = 3
    if args.in_chans is not None:
        in_chans = args.in_chans
    elif args.input_size is not None:
        in_chans = args.input_size[0]

    model = create_model(
        args.model,
        pretrained=False, # We usually load from checkpoint in val script
        num_classes=args.num_classes,
        in_chans=in_chans,
        global_pool=args.gp,
        scriptable=args.torchscript,
        **args.model_kwargs,
    )

    if args.checkpoint:
        load_checkpoint(model, args.checkpoint, args.use_ema)

    if args.reparam:
        model = reparameterize_model(model)

    param_count = sum([m.numel() for m in model.parameters()])
    _logger.info('Model %s created, param count: %d' % (args.model, param_count))

    data_config = resolve_data_config(
        vars(args),
        model=model,
        use_test_size=not args.use_train_size,
        verbose=True,
    )
    test_time_pool = False
    if args.test_pool:
        model, test_time_pool = apply_test_time_pool(model, data_config)

    model = model.to(device=device, dtype=model_dtype)
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)

    if args.torchscript:
        assert not use_amp == 'apex', 'Cannot use APEX AMP with torchscripted model'
        model = torch.jit.script(model)
    elif args.torchcompile:
        assert has_compile, 'A version of torch w/ torch.compile() is required for --compile, possibly a nightly.'
        torch._dynamo.reset()
        model = torch.compile(model, backend=args.torchcompile, mode=args.torchcompile_mode)
    elif args.aot_autograd:
        assert has_functorch, "functorch is needed for --aot-autograd"
        model = memory_efficient_fusion(model)

    if use_amp == 'apex':
        model = amp.initialize(model, opt_level='O1')

    if args.num_gpu > 1:
        model = torch.nn.DataParallel(model, device_ids=list(range(args.num_gpu)))

    criterion = nn.CrossEntropyLoss().to(device)

    # --- CUSTOM DATA SPLITTING LOGIC ---
    data['filepath'] = data['filepath'].apply(lambda p: os.path.join(args.data_dir, p))
    X_paths = np.array(data['filepath'])
    Y = np.array([class_to_num[name] for name in data['class_name']])
    groups = np.array(data['original_image_id'])

    # Deterministic Shuffle (Must match train.py)
    permutation = np.random.RandomState(args.seed).permutation(len(Y))
    X_paths, Y, groups = X_paths[permutation], Y[permutation], groups[permutation]

    _logger.info(f"Splitting data for fold {args.fold}/{args.num_folds-1} using StratifiedGroupKFold...")
    cv_splitter = StratifiedGroupKFold(n_splits=args.num_folds, shuffle=True, random_state=args.seed)
    
    all_splits = list(cv_splitter.split(X_paths, Y, groups=groups))
    train_idx, test_idx = all_splits[args.fold]

    # Recreate the Train/Val Split logic
    val_split_point = int(len(train_idx) * 0.9)
    val_idx = train_idx[val_split_point:]
    train_idx = train_idx[:val_split_point] # Not needed but kept for symmetry

    # Select indices based on requested split
    if args.split == 'validation':
        target_idx = val_idx
        _logger.info(f"Validating on Validation split (Sample count: {len(target_idx)})")
    elif args.split == 'test':
        target_idx = test_idx
        _logger.info(f"Validating on Test/Holdout split (Sample count: {len(target_idx)})")
    else:
        raise ValueError(f"Unknown split '{args.split}'. Use 'validation' or 'test'.")

    dataset = CustomDataset(X_paths[target_idx], Y[target_idx], transform=None)
    # -----------------------------------

    crop_pct = 1.0 if test_time_pool else data_config['crop_pct']
    
    if args.naflex_loader:
        model_patch_size = None
        if hasattr(model, 'embeds') and hasattr(model.embeds, 'patch_size'):
            model_patch_size = model.embeds.patch_size
        from timm.data import create_naflex_loader
        loader = create_naflex_loader(
            dataset,
            batch_size=args.batch_size,
            use_prefetcher=args.prefetcher,
            interpolation=data_config['interpolation'],
            mean=data_config['mean'],
            std=data_config['std'],
            num_workers=args.workers,
            crop_pct=crop_pct,
            crop_mode=data_config['crop_mode'],
            crop_border_pixels=args.crop_border_pixels,
            pin_memory=args.pin_mem,
            device=device,
            img_dtype=model_dtype or torch.float32,
            patch_size=model_patch_size or (16, 16),
            max_seq_len=args.naflex_max_seq_len,
            input_size=data_config['input_size'], # IMPORTANT: Passed input_size
        )
    else:
        loader = create_loader(
            dataset,
            input_size=data_config['input_size'],
            batch_size=args.batch_size,
            use_prefetcher=args.prefetcher,
            interpolation=data_config['interpolation'],
            mean=data_config['mean'],
            std=data_config['std'],
            num_workers=args.workers,
            crop_pct=crop_pct,
            crop_mode=data_config['crop_mode'],
            crop_border_pixels=args.crop_border_pixels,
            pin_memory=args.pin_mem,
            device=device,
            img_dtype=model_dtype or torch.float32,
        )

    batch_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    top3 = AverageMeter()
    top5 = AverageMeter()

    all_preds = []
    all_targets = []

    model.eval()
    with torch.inference_mode():
        # warmup
        if not args.naflex_loader:
            input = torch.randn((args.batch_size,) + tuple(data_config['input_size'])).to(device=device, dtype=model_dtype)
            if args.channels_last:
                input = input.contiguous(memory_format=torch.channels_last)
            with amp_autocast():
                model(input)

        end = time.time()
        for batch_idx, (input, target) in enumerate(loader):
            if args.no_prefetcher:
                target = target.to(device=device)
                if isinstance(input, torch.Tensor):
                    input = input.to(device=device, dtype=model_dtype)
                elif isinstance(input, dict):
                     for k, v in input.items():
                         if isinstance(v, torch.Tensor):
                             input[k] = v.to(device=device)

            if args.channels_last and isinstance(input, torch.Tensor):
                input = input.contiguous(memory_format=torch.channels_last)

            # compute output
            with amp_autocast():
                output = model(input)
                if isinstance(output, (tuple, list)):
                    output = output[0]
                loss = criterion(output, target)

            # measure accuracy and record loss
            batch_size = output.shape[0]
            acc1, acc3, acc5 = accuracy(output.detach(), target, topk=(1, 3, 5))
            losses.update(loss.item(), batch_size)
            top1.update(acc1.item(), batch_size)
            top3.update(acc3.item(), batch_size)
            top5.update(acc5.item(), batch_size)

            # Collect predictions for sklearn metrics
            predictions = torch.argmax(output, dim=1)
            all_preds.append(predictions.cpu())
            all_targets.append(target.cpu())

            # measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()

            if batch_idx % args.log_freq == 0:
                _logger.info(
                    'Test: [{0:>4d}/{1}]  '
                    'Time: {batch_time.val:.3f}s ({batch_time.avg:.3f}s, {rate_avg:>7.2f}/s)  '
                    'Loss: {loss.val:>7.4f} ({loss.avg:>6.4f})  '
                    'Acc@1: {top1.val:>7.3f} ({top1.avg:>7.3f})  '
                    'Acc@3: {top3.val:>7.3f} ({top3.avg:>7.3f})  '
                    'Acc@5: {top5.val:>7.3f} ({top5.avg:>7.3f})'.format(
                        batch_idx,
                        len(loader),
                        batch_time=batch_time,
                        rate_avg=batch_size / batch_time.avg,
                        loss=losses,
                        top1=top1,
                        top3=top3,
                        top5=top5
                    )
                )

    # --- Extended Metrics Calculation (ORIGINAL FINE-GRAINED) ---
    all_preds_idx = torch.cat(all_preds).numpy()
    all_targets_idx = torch.cat(all_targets).numpy()

    bal_acc = balanced_accuracy_score(all_targets_idx, all_preds_idx)
    print(f"\nBalanced Accuracy (Fine-Grained): {bal_acc:.4f}\n")
    
    print("Classification Report (Fine-Grained):")
    print(classification_report(all_targets_idx, all_preds_idx, target_names=class_names, labels=np.unique(all_targets_idx), digits=4))

    # Confusion Matrix Plotting (Fine-Grained)
    cm = confusion_matrix(all_targets_idx, all_preds_idx, labels = np.unique(all_targets_idx), normalize='true')
    
    plt.figure(figsize=(16, 12))
    sns.heatmap(cm, annot=True, cmap='Blues', xticklabels=[class_names[i] for i in np.unique(all_targets_idx)], yticklabels=[class_names[i] for i in np.unique(all_targets_idx)], annot_kws={'fontsize': 8}, fmt='.2f')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    model_name = os.path.basename(args.checkpoint) if args.checkpoint else args.model
    save_dir = os.path.dirname(args.checkpoint) if args.checkpoint else '.'
    
    plt.title(f'Confusion Matrix - {model_name}')
    plot_path = os.path.join(save_dir, f'{os.path.splitext(model_name)[0]}_confusion_matrix.png')
    plt.savefig(plot_path, bbox_inches='tight')
    plt.close() # Close to free memory
    print(f"Confusion matrix saved to: {plot_path}")

    # ==========================================================================
    # --- ORDER LEVEL EVALUATION (NEW) ---
    # ==========================================================================
    print("\n" + "="*50)
    print(" HIERARCHICAL ORDER-LEVEL EVALUATION ")
    print("="*50 + "\n")

    # Map indices back to string class names, then map class names to Orders
    pred_class_names = [class_names[i] for i in all_preds_idx]
    target_class_names = [class_names[i] for i in all_targets_idx]

    pred_orders = [get_order_from_functional_group(c, TAXONOMIC_RANKS) for c in pred_class_names]
    target_orders = [get_order_from_functional_group(c, TAXONOMIC_RANKS) for c in target_class_names]

    # Calculate Metrics on Orders
    # unique_orders = sorted(list(set(target_orders) | set(pred_orders)))
    
    order_acc = accuracy_score(target_orders, pred_orders)
    order_bal_acc = balanced_accuracy_score(target_orders, pred_orders)
    
    print(f"Order-Level Accuracy: {order_acc:.4f}")
    print(f"Order-Level Balanced Accuracy: {order_bal_acc:.4f}\n")
    
    print("Order-Level Classification Report:")
    print(classification_report(target_orders, pred_orders, labels=np.unique(target_orders), digits=4))

    # Confusion Matrix Plotting (Order-Level)
    cm_order = confusion_matrix(target_orders, pred_orders, labels=np.unique(target_orders), normalize='true')
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm_order, annot=True, cmap='Greens', xticklabels=np.unique(target_orders), yticklabels=np.unique(target_orders), annot_kws={'fontsize': 10}, fmt='.2f')
    plt.ylabel('True Order')
    plt.xlabel('Predicted Order')
    plt.title(f'Order-Level Confusion Matrix - {model_name}')
    
    plot_path_order = os.path.join(save_dir, f'{os.path.splitext(model_name)[0]}_confusion_matrix_ORDER_LEVEL.png')
    plt.savefig(plot_path_order, bbox_inches='tight')
    plt.close()
    print(f"Order-level confusion matrix saved to: {plot_path_order}")
    print("="*50 + "\n")
    # ==========================================================================

    results = OrderedDict(
        model=args.model,
        top1=round(top1.avg, 4), top1_err=round(100 - top1.avg, 4),
        top3=round(top3.avg, 4), top3_err=round(100 - top3.avg, 4),
        top5=round(top5.avg, 4), top5_err=round(100 - top5.avg, 4),
        balanced_acc=round(bal_acc, 4),
        order_acc=round(order_acc, 4),
        order_balanced_acc=round(order_bal_acc, 4),
        param_count=round(param_count / 1e6, 2),
        img_size=data_config['input_size'][-1],
        crop_pct=crop_pct,
        interpolation=data_config['interpolation'],
    )

    # _logger.info(' * Acc@1 {:.3f} ({:.3f}) BalAcc {:.3f} | OrderAcc {:.3f} OrderBalAcc {:.3f}'.format(
    #    results['top1'], results['top1_err'], results['balanced_acc'], results['order_acc'], results['order_balanced_acc']))

    _logger.info(' *FINE-GRAINED: Acc@1 {:.3f} ({:.3f}) Acc@3 {:.3f} ({:.3f}) Acc@5 {:.3f} ({:.3f}) BalAcc {:.3f}'.format(
        results['top1'], 
        results['top1_err'], 
        results['top3'], 
        results['top3_err'], 
        results['top5'], 
        results['top5_err'], 
        results['balanced_acc'])
    )
    return results


def main():
    setup_default_logging()
    args = parser.parse_args()
    
    if args.checkpoint:
        validate(args)
    else:
        _logger.warning("No checkpoint specified! Validating standard pretrained model or random init.")
        validate(args)

if __name__ == '__main__':
    main()