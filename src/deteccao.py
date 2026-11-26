import cv2
import numpy as np
from pathlib import Path


def carregar_modelo():
    caminho = Path(cv2.data.haarcascades) / 'haarcascade_russian_plate_number.xml'
    modelo = cv2.CascadeClassifier(str(caminho))
    if modelo.empty():
        raise RuntimeError('Haar Cascade indisponível')
    return modelo


def detectar(imagem, modelo):
    # Faixa azul Mercosul: complemento geométrico ao Haar, sem OCR.
    hsv = cv2.cvtColor(imagem, cv2.COLOR_BGR2HSV)
    azul = cv2.inRange(hsv, (90, 65, 35), (145, 255, 255))
    azul = cv2.morphologyEx(azul, cv2.MORPH_CLOSE, np.ones((3, 19), np.uint8))
    contornos, _ = cv2.findContours(azul, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)
    caixas = modelo.detectMultiScale(cinza, 1.05, 3, minSize=(40, 12))
    candidatos = []
    H,W = cinza.shape
    for c in contornos:
        x,y,w,h = cv2.boundingRect(c)
        if w < W*.09 or w < 45 or w/h < 3 or w/h > 35: continue
        rect = cv2.minAreaRect(c)
        pts = cv2.boxPoints(rect)
        # A faixa fornece direção e largura; a placa se estende abaixo dela.
        pts = sorted(pts, key=lambda p:p[0])
        a,b = sorted(pts[:2],key=lambda p:p[1]); d,e = sorted(pts[2:],key=lambda p:p[1])
        v = d-a; largura = np.linalg.norm(v)
        if largura < 40: continue
        normal = np.array([-v[1],v[0]])/largura
        altura = largura/3.2
        q = np.float32([a,d,d+normal*altura,a+normal*altura])
        if np.min(q)<0 or np.max(q[:,0])>=W or np.max(q[:,1])>=H: continue
        roi = cv2.warpPerspective(cinza,cv2.getPerspectiveTransform(q,np.float32([[0,0],[319,0],[319,99],[0,99]])),(320,100))
        corpo=roi[30:90,12:-12]
        contraste=np.percentile(corpo,85)-np.percentile(corpo,15)
        apoio=max([max(0,min(x+w,X+ww)-max(x,X))/w for X,Y,ww,hh in caixas if Y-hh*.3<y<Y+hh*.6] or [0])
        score=contraste/100 + apoio*.7 + min(w/W,.6) + min(w/h,15)*.025
        candidatos.append((score,q))
    if candidatos: return max(candidatos,key=lambda c:c[0])[1]
    if len(caixas):
        x,y,w,h=max(caixas,key=lambda c:c[2]*c[3]); return np.float32([[x,y],[x+w,y],[x+w,y+h],[x,y+h]])
    return None
