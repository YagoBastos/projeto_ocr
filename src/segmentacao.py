import cv2
import numpy as np


def segmentar(imagem, pontos):
    a,b,c,d=pontos
    w=int(max(np.linalg.norm(b-a),np.linalg.norm(c-d)))
    h=int(max(np.linalg.norm(d-a),np.linalg.norm(c-b)))
    if w<20 or h<10: raise ValueError('ROI pequena')
    destino=np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
    placa=cv2.warpPerspective(imagem,cv2.getPerspectiveTransform(pontos,destino),(w,h))
    return placa


def normalizar(placa):
    h,w=placa.shape[:2]
    img=cv2.resize(placa,(600,round(h*600/w)),interpolation=cv2.INTER_CUBIC)
    g=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    # Componentes altos e alinhados identificam a linha de caracteres.
    b=cv2.adaptiveThreshold(g,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,41,9)
    _,_,stats,_=cv2.connectedComponentsWithStats(b)
    H,W=g.shape
    candidatos=[(x,y,ww,hh) for x,y,ww,hh,a in stats[1:] if .15*H<hh<.85*H and 7<ww<.18*W and .15<ww/hh<1.5 and a>ww*hh*.12 and y+hh/2>H*.25]
    grupos=[]
    for x,y,ww,hh in candidatos:
        grupo=[c for c in candidatos if abs((c[1]+c[3]/2)-(y+hh/2))<max(10,hh*.35) and .55<c[3]/hh<1.7]
        grupos.append(grupo)
    grupo=max(grupos,key=lambda a:len(a),default=[])
    if len(grupo)>=4:
        x0=min(c[0] for c in grupo); x1=max(c[0]+c[2] for c in grupo)
        y0=min(c[1] for c in grupo); y1=max(c[1]+c[3] for c in grupo)
        # Preserva as extremidades mesmo se algum caractere não formar componente.
        margem=int(np.median([c[2] for c in grupo])*.45)
        return img[max(0,y0-5):min(H,y1+5),max(0,min(x0-margem,int(W*.10))):min(W,max(x1+margem,int(W*.96)))]
    return img[int(H*.22):int(H*.85),int(W*.08):int(W*.98)]
