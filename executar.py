import re,time,os
import cv2 as cv
import numpy as np
from processamento import BASE, detectar, variantes
ALFABETO='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
PADRAO=re.compile(r'[A-Z]{3}[0-9][A-Z0-9][0-9]{2}')
def executar(motor):
    if motor=='tesseract':
        import pytesseract as t
        if os.getenv('TESSERACT_CMD'): t.pytesseract.tesseract_cmd=os.environ['TESSERACT_CMD']
        def ler(im):
            d=t.image_to_data(im,config=f'--psm 7 --oem 3 -c tessedit_char_whitelist={ALFABETO}',output_type=t.Output.DICT)
            pares=[(s,float(c)/100) for s,c in zip(d['text'],d['conf']) if s.strip() and float(c)>=0]
            return ''.join(s for s,c in pares),np.mean([c for s,c in pares]) if pares else 0
    else:
        import easyocr
        leitor=easyocr.Reader(['en'],gpu=False)
        def ler(im):
            r=leitor.readtext(im,allowlist=ALFABETO,detail=1)
            r.sort(key=lambda x:min(p[0] for p in x[0]))
            return ''.join(x[1] for x in r),np.mean([x[2] for x in r]) if r else 0
    saida=BASE/'resultados'; saida.mkdir(exist_ok=True); linhas=[]; detalhes=[]
    for f in sorted((BASE/'dataset').glob('*.JPG'),key=lambda p:int(p.stem)):
        inicio=time.perf_counter(); placa,bordas,marcada=detectar(cv.imread(str(f))); pasta=saida/'segmentacao'/f.stem; pasta.mkdir(parents=True,exist_ok=True); cv.imwrite(str(pasta/'bordas.png'),bordas)
        if placa is None: linhas.append(f'{f.name}\tSEM_DETECCAO\t-\t-'); continue
        cv.imwrite(str(pasta/'placa.png'),placa); cv.imwrite(str(pasta/'deteccao.jpg'),marcada); opcoes=[]
        for nome,im in variantes(placa).items():
            cv.imwrite(str(pasta/f'{nome}.png'),im); texto,conf=ler(im); texto=re.sub('[^A-Z0-9]','',texto.upper()); valido=bool(PADRAO.fullmatch(texto)); opcoes.append((valido,conf,texto,nome)); detalhes.append(f'{f.name}\t{nome}\t{texto}\t{conf:.3f}')
        valido,conf,texto,nome=max(opcoes); linhas.append(f'{f.name}\t{texto or "SEM_TEXTO"}\t{nome}\t{valido}\t{time.perf_counter()-inicio:.3f}')
    (saida/f'{motor}.txt').write_text('imagem\ttexto\tvariante\tformato_valido\tsegundos\n'+'\n'.join(linhas)+'\n',encoding='utf-8'); (saida/f'{motor}_variantes.txt').write_text('imagem\tvariante\ttexto\tconfianca\n'+'\n'.join(detalhes)+'\n',encoding='utf-8')
