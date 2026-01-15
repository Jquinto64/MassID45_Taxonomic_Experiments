import matplotlib.pyplot as plt
import pandas as pd
import os, glob
import cv2

img_dir = "/home/jquinto/projects/aip-gwtaylor/jquinto/scratch/lifeplan_cropped_images_tax_swinir"
imgs, areas = [], []
for image_path in glob.glob(os.path.join(img_dir, '**', '*.png'), recursive=True):
    # print(image_path)
    im = cv2.imread(image_path)
    h, w = im.shape[0], im.shape[1]
    areas.append(h*w)
    if h*w >= 700000:
        print(image_path, im.shape)
print(len(areas))
print(pd.DataFrame(pd.Series(areas)).describe())
fig, ax = plt.subplots()
ax.hist(areas)
fig.savefig("img_distribution_cropped.png")
plt.show()

