from pathlib import Path
import cv2 as cv
import numpy as np

BASE = Path(__file__).resolve().parent

def detectar(im):
    # A faixa azul Mercosul complementa a segmentação por bordas.
    hsv = cv.cvtColor(im, cv.COLOR_BGR2HSV)
    azul = cv.inRange(hsv, (100, 105, 25), (135, 255, 255))
    azul = cv.morphologyEx(azul, cv.MORPH_CLOSE, np.ones((3, 15), np.uint8))
    contornos, _ = cv.findContours(azul, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    H,W = im.shape[:2]
    candidatos = []
    for c in contornos:
        r = cv.minAreaRect(c)
        a,b = r[1]; largura, altura = max(a,b), min(a,b)
        if largura < W*.08 or altura < 2 or not 3.5 < largura/altura < 35: continue
        candidatos.append((largura * altura * (1 if 5 < largura/altura < 20 else .3), r))
    cinza = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    bordas = cv.Canny(cv.GaussianBlur(cinza,(5,5),0),60,160)
    if candidatos:
        _,r = max(candidatos,key=lambda x:x[0]); p = cv.boxPoints(r)
        p = p[np.argsort(p[:,0])]; esq=p[:2][np.argsort(p[:2,1])]; dir=p[2:][np.argsort(p[2:,1])]
        tl,bl=esq; tr,br=dir
        v=(tr-tl); n=np.array([-v[1],v[0]])/np.linalg.norm(v)
        # Estima a altura da placa pela proporção física da placa Mercosul.
        w=np.linalg.norm(v); tl=tl-v*.025-n*w*.015; tr=tr+v*.06-n*w*.015
        pts=np.float32([tl,tr,tr+n*w*.25,tl+n*w*.25])
    else:
        contornos,_=cv.findContours(cv.dilate(bordas,np.ones((3,3),np.uint8)),cv.RETR_LIST,cv.CHAIN_APPROX_SIMPLE)
        candidatos=[]
        for c in contornos:
            p=cv.approxPolyDP(c,.025*cv.arcLength(c,True),True); x,y,w,h=cv.boundingRect(p)
            if len(p)==4 and cv.isContourConvex(p) and 2<w/max(h,1)<5.3 and .005*W*H<cv.contourArea(p)<.55*W*H:
                candidatos.append((cv.contourArea(p),p))
        if not candidatos: return None,bordas,None
        p=max(candidatos,key=lambda x:x[0])[1].reshape(4,2).astype(np.float32); s=p.sum(1); d=np.diff(p,axis=1).ravel(); pts=np.float32([p[s.argmin()],p[d.argmin()],p[s.argmax()],p[d.argmax()]])
    placa=cv.warpPerspective(im,cv.getPerspectiveTransform(pts,np.float32([[0,0],[599,0],[599,219],[0,219]])),(600,220))
    marcada=im.copy(); cv.polylines(marcada,[pts.astype(np.int32)],True,(0,255,0),3)
    return placa,bordas,marcada

def variantes(placa):
    # Remove a faixa superior e as margens antes do OCR.
    cinza=cv.cvtColor(placa[48:218,35:585],cv.COLOR_BGR2GRAY)
    cinza=cv.createCLAHE(2.0,(8,8)).apply(cinza)
    _,otsu=cv.threshold(cinza,0,255,cv.THRESH_BINARY+cv.THRESH_OTSU)
    adapt=cv.adaptiveThreshold(cinza,255,cv.ADAPTIVE_THRESH_GAUSSIAN_C,cv.THRESH_BINARY,31,11)
    return {'cinza':cinza,'otsu':otsu,'adaptativo':adapt}
