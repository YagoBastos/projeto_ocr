import cv2
import pytesseract
from .pos_processamento import ALFABETO

def reconhecer(imagem,psm=7):
    if imagem.ndim==3: imagem=cv2.cvtColor(imagem,cv2.COLOR_BGR2RGB)
    dados=pytesseract.image_to_data(imagem,lang='eng',config=f'--oem 3 --psm {psm} -c tessedit_char_whitelist={ALFABETO}',output_type=pytesseract.Output.DICT,timeout=15)
    partes=[(t,float(c)) for t,c in zip(dados['text'],dados['conf']) if t.strip()]
    return ' '.join(t for t,c in partes),sum(max(0,c)*len(t) for t,c in partes)/max(1,sum(len(t) for t,c in partes))/100
