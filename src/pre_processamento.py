import cv2
import numpy as np


def variantes(imagem):
    cinza=cv2.cvtColor(imagem,cv2.COLOR_BGR2GRAY)
    def otsu(g): return cv2.threshold(g,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1]
    binaria=otsu(cinza)
    contraste=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,4)).apply(cinza)
    imagens={'original':imagem,'cinza':cinza,'otsu':binaria,
             'adaptativo':cv2.adaptiveThreshold(cinza,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY,31,11),
             'blur_otsu':otsu(cv2.GaussianBlur(cinza,(3,3),0)), 'clahe_otsu':otsu(contraste),
             'simples':cv2.threshold(cinza,127,255,cv2.THRESH_BINARY)[1]}
    for nome,op in [('opening',cv2.MORPH_OPEN),('closing',cv2.MORPH_CLOSE),('erosao',cv2.MORPH_ERODE),('dilatacao',cv2.MORPH_DILATE)]:
        imagens[nome]=255-cv2.morphologyEx(255-binaria,op,np.ones((2,2),np.uint8))
    return {k:cv2.copyMakeBorder(v,12,12,12,12,cv2.BORDER_CONSTANT,value=(255,255,255) if v.ndim==3 else 255) for k,v in imagens.items()}
