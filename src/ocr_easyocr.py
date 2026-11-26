from .pos_processamento import ALFABETO
import cv2

def carregar(gpu=False):
    import easyocr
    return easyocr.Reader(['en'],gpu=gpu)

def reconhecer(imagem,leitor,modo='recognize'):
    # ROI já contém uma linha; recognize evita uma segunda detecção.
    if modo=="recognize" and imagem.ndim==3: imagem=cv2.cvtColor(imagem,cv2.COLOR_BGR2GRAY)
    funcao=leitor.recognize if modo=='recognize' else leitor.readtext
    partes=funcao(imagem,detail=1,allowlist=ALFABETO,paragraph=False)
    partes=sorted(partes,key=lambda p:min(x[0] for x in p[0]))
    return ' '.join(p[1] for p in partes),sum(p[2]*len(p[1]) for p in partes)/max(1,sum(len(p[1]) for p in partes))
