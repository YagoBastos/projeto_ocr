import argparse
import json
import time
from pathlib import Path
import cv2
import numpy as np
from src.deteccao import carregar_modelo,detectar
from src.segmentacao import segmentar,normalizar
from src.pre_processamento import variantes
from src import ocr_tesseract as tess,ocr_easyocr as easy
from src.pos_processamento import limpar,valido,escolher,distancia

BASE=Path(__file__).resolve().parent

def salvar(caminho,imagem):
    ok,buffer=cv2.imencode('.png',imagem)
    if not ok: raise IOError(str(caminho))
    buffer.tofile(str(caminho))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--gpu',action='store_true')
    parser.add_argument('--testar',action='store_true',help='Avalia todas as variantes e configurações')
    parser.add_argument('--referencias',type=Path,default=BASE/'gabarito.json',help='JSON externo com gabarito, usado apenas após OCR')
    args=parser.parse_args()
    saida=BASE/'resultados'
    for pasta in ('placas_extraidas','placas_processadas'): (saida/pasta).mkdir(parents=True,exist_ok=True)
    inicio=time.perf_counter(); modelo=carregar_modelo(); leitor=None
    try: leitor=easy.carregar(args.gpu)
    except Exception as e: print('EasyOCR indisponível:',e)
    inicializacao=time.perf_counter()-inicio; inicio=time.perf_counter()
    arquivos=sorted((p for p in (BASE/'dataset').iterdir() if p.suffix.lower() in ('.jpg','.jpeg','.png')),key=lambda p:(not p.stem.isdigit(),int(p.stem) if p.stem.isdigit() else p.name))
    registros={m:{} for m in ('tesseract','easyocr')}; tempos=dict.fromkeys(registros,0.0); detectadas=0; segmentadas=0
    for p in arquivos:
        etapa='CARREGAMENTO'
        try:
            im=cv2.imdecode(np.fromfile(str(p),np.uint8),cv2.IMREAD_COLOR)
            if im is None: raise ValueError('imagem ilegível')
            etapa='DETECCAO'; pontos=detectar(im,modelo)
            if pontos is None: raise ValueError('sem candidato')
            detectadas+=1; etapa='SEGMENTACAO'; placa=segmentar(im,pontos); faixa=normalizar(placa); segmentadas+=1
            salvar(saida/'placas_extraidas'/f'{p.stem}.png',placa)
            vs=variantes(faixa)
        except Exception as e:
            for r in registros.values(): r[p.name]='FALHA_DE_'+etapa
            print(p.name,etapa,e); continue
        nomes=list(vs) if args.testar else ['cinza','otsu','adaptativo']
        # Mesmas variantes para ambos, inclusive no modo rápido.
        for nome in nomes: salvar(saida/'placas_processadas'/f'{p.stem}_{nome}.png',vs[nome])
        for motor in registros:
            tentativas=[]; t0=time.perf_counter()
            try:
                if motor=='easyocr' and leitor is None: raise RuntimeError('modelo indisponível')
                for nome in nomes:
                    configs=([7,8,13] if args.testar else [7]) if motor=='tesseract' else (['recognize','readtext'] if args.testar else ['recognize'])
                    for config in configs:
                        bruto,conf=tess.reconhecer(vs[nome],config) if motor=='tesseract' else easy.reconhecer(vs[nome],leitor,config)
                        tentativas.append(dict(variante=nome,config=config,bruto=bruto,confianca=conf))
                melhor=escolher(tentativas); texto=limpar(melhor['bruto']); registros[motor][p.name]=texto or 'FALHA_DE_RECONHECIMENTO'
            except Exception as e:
                registros[motor][p.name]='FALHA_DE_RECONHECIMENTO'; print(motor,p.name,e)
            tempos[motor]+=time.perf_counter()-t0
        print(p.name,*(registros[m][p.name] for m in registros))
    for motor,r in registros.items(): (saida/f'{motor}.txt').write_text(''.join(f'{n} | {v}\n' for n,v in r.items()),encoding='utf-8')
    total=time.perf_counter()-inicio
    resumo={'imagens':len(arquivos),'candidatos_detectados':detectadas,'recortes_gerados':segmentadas,'inicializacao_s':inicializacao,'total_s':total,'media_s':total/max(1,len(arquivos)),'ocr_s':tempos}
    for motor,r in registros.items(): resumo[motor]={'validos':sum(map(valido,r.values())),'falhas':sum(v.startswith('FALHA_') for v in r.values()),'invalidos_sem_falhas':sum(not valido(v) and not v.startswith('FALHA_') for v in r.values())}
    ref={}
    if args.referencias.is_file():
        ref=json.loads(args.referencias.read_text(encoding='utf-8'))
        if set(ref)!=set(p.name for p in arquivos) or not all(valido(v) for v in ref.values()): raise ValueError('Referências incompletas ou inválidas')
        for motor,r in registros.items():
            resumo[motor]['acerto_pct']=100*sum(r[n]==v for n,v in ref.items())/len(ref)
            resumo[motor]['cer_pct']=100*sum(distancia('' if r[n].startswith('FALHA_') else r[n],v) for n,v in ref.items())/sum(map(len,ref.values()))
    largura=26
    linhas=[f'{"GABARITO":<{largura}} | {"TESSERACT":<{largura}} | EASYOCR']
    for p in arquivos:
        linhas.append(f'{ref.get(p.name, "NAO_CONFIRMADO"):<{largura}} | {registros["tesseract"][p.name]:<{largura}} | {registros["easyocr"][p.name]}')
    (saida/'comparativo.txt').write_text('\n'.join(linhas)+'\n',encoding='utf-8')
    print(json.dumps(resumo,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
