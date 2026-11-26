from pathlib import Path
import cv2 as cv
import numpy as np

BASE = Path(__file__).resolve().parent

def detectar_professor(im):
    # 1. Escala de cinza e detecção de bordas
    cinza = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    suavizada = cv.GaussianBlur(cinza, (5, 5), 0)
    bordas = cv.Canny(suavizada, 60, 160)
    bordas = cv.dilate(
        bordas, np.ones((3, 3), np.uint8), iterations=1
    )

    # 2. Identificação dos contornos
    contornos, _ = cv.findContours(
        bordas, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE
    )

    candidatos = []
    altura, largura = im.shape[:2]

    # 3. Seleção dos possíveis formatos de placa
    for contorno in contornos:
        perimetro = cv.arcLength(contorno, True)
        poligono = cv.approxPolyDP(
            contorno, 0.025 * perimetro, True
        )

        if len(poligono) != 4 or not cv.isContourConvex(poligono):
            continue

        x, y, w, h = cv.boundingRect(poligono)
        proporcao = w / max(h, 1)
        area = cv.contourArea(poligono)

        if not (2.0 <= proporcao <= 5.3):
            continue

        if not (0.015 * largura * altura <= area <= 0.55 * largura * altura):
            continue

        candidatos.append((area, poligono))

    # 4. Verificação da existência de candidatos
    if not candidatos:
        return None, bordas, None

    # 5. Seleção do maior candidato
    candidatos.sort(key=lambda item: item[0], reverse=True)
    poligono = candidatos[0][1]

    marcada = im.copy()

    for _, candidato in candidatos[:10]:
        cv.polylines(marcada, [candidato], True, (0, 180, 255), 2)

    cv.polylines(marcada, [poligono], True, (0, 255, 0), 4)

    # 6. Ordenação dos cantos da placa
    pontos = poligono.reshape(4, 2).astype(np.float32)
    soma = pontos.sum(axis=1)
    diferenca = np.diff(pontos, axis=1).ravel()

    origem = np.array([
        pontos[np.argmin(soma)],
        pontos[np.argmin(diferenca)],
        pontos[np.argmax(soma)],
        pontos[np.argmax(diferenca)]
    ], dtype=np.float32)

    # 7. Correção de perspectiva
    destino = np.array([
        [0, 0], [599, 0], [599, 219], [0, 219]
    ], dtype=np.float32)

    matriz = cv.getPerspectiveTransform(origem, destino)
    placa = cv.warpPerspective(im, matriz, (600, 220))

    return placa, bordas, marcada

# Extensão autoral: propostas por cor e avaliação pela linha de caracteres.

def normalizar(cinza):
    fundo = cv.GaussianBlur(cinza, (0, 0), 19)
    corrigida = cv.divide(cinza, np.maximum(fundo, 1), scale=220)
    return cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(corrigida)

def caixas_caracteres(cinza):
    h, w = cinza.shape
    melhores = []
    for mascara in (cv.threshold(cinza, 0, 255, cv.THRESH_BINARY_INV+cv.THRESH_OTSU)[1], cv.adaptiveThreshold(cinza,255,cv.ADAPTIVE_THRESH_GAUSSIAN_C,cv.THRESH_BINARY_INV,31,11)):
        n, _, stats, _ = cv.connectedComponentsWithStats(mascara)
        caixas = [(int(x),int(y),int(a),int(b)) for x,y,a,b,area in stats[1:] if .23*h <= b <= .88*h and .012*w <= a <= .19*w and .08 <= a/b <= 1.1 and area >= .12*a*b and x>0 and y>0 and x+a<w and y+b<h]
        for x,y,a,b in caixas:
            grupo = sorted([c for c in caixas if .65*b <= c[3] <= 1.4*b and abs(c[1]+c[3]/2-y-b/2)<.19*b])
            if (min(len(grupo),7),-abs(len(grupo)-7)) > (min(len(melhores),7),-abs(len(melhores)-7)):
                melhores=grupo
    return melhores

def detectar(im):
    original,bordas,marcada = detectar_professor(im)
    hsv=cv.cvtColor(im,cv.COLOR_BGR2HSV)
    mascara=cv.inRange(hsv,np.array([90,65,45]),np.array([145,255,255]))
    h,w=im.shape[:2]
    mascara=cv.morphologyEx(mascara,cv.MORPH_CLOSE,cv.getStructuringElement(cv.MORPH_RECT,(max(3,w//150),3)))
    contornos,_=cv.findContours(mascara,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
    propostas=[]
    if original is not None: propostas.append((original,marcada))
    for c in sorted(contornos,key=cv.contourArea,reverse=True)[:30]:
        rect=cv.minAreaRect(c); pontos=cv.boxPoints(rect)
        # Eixo longo da faixa azul e perpendicular orientada para baixo.
        lados=np.roll(pontos,-1,axis=0)-pontos
        eixo=lados[np.argmax(np.linalg.norm(lados,axis=1))]; comprimento=np.linalg.norm(eixo)
        espessura=min(rect[1])
        if comprimento<max(30,.035*w) or espessura<2 or comprimento/espessura<3: continue
        u=eixo/comprimento
        if u[0]<0: u=-u
        v=np.array([-u[1],u[0]])
        if v[1]<0: v=-v
        if abs(u[1])>.65: continue
        centro=np.array(rect[0]); topo=centro-v*espessura*.7
        for fator in (1.0,1.15):
            a=topo-u*comprimento*.54; b=topo+u*comprimento*.54
            d=a+v*comprimento*.39*fator; e=b+v*comprimento*.39*fator
            origem=np.float32([a,b,e,d]); destino=np.float32([[0,0],[599,0],[599,219],[0,219]])
            placa=cv.warpPerspective(im,cv.getPerspectiveTransform(origem,destino),(600,220),borderMode=cv.BORDER_REPLICATE)
            desenho=im.copy(); cv.polylines(desenho,[origem.astype(np.int32)],True,(0,255,0),4)
            propostas.append((placa,desenho))
    def nota(item):
        p=item[0]; g=cv.cvtColor(p,cv.COLOR_BGR2GRAY); caixas=caixas_caracteres(normalizar(g)); n=len(caixas)
        azul=cv.inRange(cv.cvtColor(p,cv.COLOR_BGR2HSV),np.array([90,65,45]),np.array([145,255,255]))
        return min(n,7)-.5*abs(n-7)+2*np.mean(azul[:55]>0)-2*np.mean(azul[80:]>0)
    if not propostas: return None,bordas,None
    p,m=max(propostas,key=nota)
    return p,bordas,m

def variantes(placa):
    cinza=cv.cvtColor(placa,cv.COLOR_BGR2GRAY); norm=normalizar(cinza)
    resultado={'inteira':placa,'normalizada':norm}
    caixas=caixas_caracteres(norm)
    if len(caixas)>=4:
        h,w=norm.shape; margem=int(.06*w)
        x=max(0,min(c[0] for c in caixas)-margem); y=max(0,min(c[1] for c in caixas)-12)
        X=min(w,max(c[0]+c[2] for c in caixas)+margem); Y=min(h,max(c[1]+c[3] for c in caixas)+12)
        faixa=norm[y:Y,x:X]
        resultado['faixa']=faixa
        resultado['faixa_otsu']=cv.threshold(faixa,0,255,cv.THRESH_BINARY+cv.THRESH_OTSU)[1]
        resultado['faixa_adaptativa']=cv.adaptiveThreshold(faixa,255,cv.ADAPTIVE_THRESH_GAUSSIAN_C,cv.THRESH_BINARY,31,11)
        if len(caixas)==7:
            partes=[]
            for x,y,w,h in caixas:
                letra=norm[y:y+h,x:x+w]; letra=cv.threshold(letra,0,255,cv.THRESH_BINARY+cv.THRESH_OTSU)[1]
                letra=cv.resize(letra,(max(1,round(w*100/h)),100)); partes.append(cv.copyMakeBorder(letra,12,12,8,8,cv.BORDER_CONSTANT,value=255))
            resultado['isolados']=np.hstack(partes)
    resultado['otsu']=cv.threshold(norm,0,255,cv.THRESH_BINARY+cv.THRESH_OTSU)[1]
    return {k:cv.resize(v,None,fx=2,fy=2,interpolation=cv.INTER_CUBIC) for k,v in resultado.items()}
