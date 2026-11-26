import re
import time
import os
from collections import defaultdict, Counter
import cv2 as cv
import numpy as np
from processamento import BASE, detectar, variantes

ALFABETO = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
PADRAO = re.compile(r'[A-Z]{3}[0-9][A-Z0-9][0-9]{2}')


def escolher(opcoes):
    # Votação somente entre leituras de sete caracteres, sem inventar posições.
    candidatas = [o for o in opcoes if len(o[2]) == 7 and o[0]]
    unicas = {}
    for o in candidatas:
        chave = o[3].split('_psm')[0]
        if chave not in unicas or o[1] > unicas[chave][1]: unicas[chave] = o
    if len(unicas) >= 3:
        votos = list(unicas.values())
        texto = ''.join(Counter(o[2][i] for o in votos).most_common(1)[0][0] for i in range(7))
        if PADRAO.fullmatch(texto) and all(sum(o[2][i]==texto[i] for o in votos)>len(votos)/2 for i in range(7)):
            return True, float(np.mean([o[1] for o in votos])), texto, 'votacao'
    grupos = defaultdict(list)
    for opcao in opcoes:
        grupos[opcao[2]].append(opcao)
    # Prioriza formato válido, concordância entre imagens e confiança.
    def pontuar(grupo):
        variantes_distintas = {o[3].split('_psm')[0] for o in grupo}
        return (grupo[0][0], bool(grupo[0][2]), len(variantes_distintas),
                max(o[1] for o in grupo))
    grupo = max(grupos.values(), key=pontuar)
    return max(grupo, key=lambda o: o[1])


def executar(motor):
    if motor == 'tesseract':
        import pytesseract as t
        if os.getenv('TESSERACT_CMD'):
            t.pytesseract.tesseract_cmd = os.environ['TESSERACT_CMD']

        def ler(im):
            if im.ndim == 3:
                im = cv.cvtColor(im, cv.COLOR_BGR2RGB)
            for psm in (7, 8, 13):
                config = f'--oem 3 --psm {psm} -c tessedit_char_whitelist={ALFABETO}'
                
                dados = t.image_to_data(im, config=config, output_type=t.Output.DICT)
                pares = [(s, float(c)/100) for s, c in zip(dados['text'], dados['conf'])
                         if s.strip() and float(c) >= 0]
                texto = ''.join(s for s, _ in pares)
                conf = np.mean([c for _, c in pares]) if pares else 0
                yield f'_psm{psm}', texto, conf
    elif motor == 'easyocr':
        import easyocr
        leitor = easyocr.Reader(['en'], gpu=False)

        def ler(im):
            r = leitor.readtext(im, allowlist=ALFABETO, detail=1, paragraph=False)
            r.sort(key=lambda x: min(p[0] for p in x[0]))
            yield '', ''.join(x[1] for x in r), np.mean([x[2] for x in r]) if r else 0
    else:
        raise ValueError('Motor desconhecido')

    saida = BASE / 'resultados'
    saida.mkdir(exist_ok=True)
    linhas, detalhes = [], []
    for f in sorted((BASE / 'dataset').glob('*.JPG'), key=lambda p: int(p.stem)):
        inicio = time.perf_counter()
        imagem = cv.imread(str(f))
        if imagem is None:
            linhas.append(f'{f.name}\tERRO_IMAGEM\t-\tFalse\t{time.perf_counter()-inicio:.3f}')
            continue
        placa, bordas, marcada = detectar(imagem)
        pasta = saida / 'segmentacao' / f.stem
        pasta.mkdir(parents=True, exist_ok=True)
        cv.imwrite(str(pasta / 'bordas.png'), bordas)
        if placa is None:
            linhas.append(f'{f.name}\tSEM_DETECCAO\t-\tFalse\t{time.perf_counter()-inicio:.3f}')
            continue
        cv.imwrite(str(pasta / 'placa.png'), placa)
        cv.imwrite(str(pasta / 'deteccao.jpg'), marcada)
        opcoes = []
        for nome, im in variantes(placa).items():
            cv.imwrite(str(pasta / f'{nome}.png'), im)
            for sufixo, texto, conf in ler(im):
                variante = nome + sufixo
                texto = re.sub('[^A-Z0-9]', '', texto.upper())
                valido = bool(PADRAO.fullmatch(texto))
                opcoes.append((valido, conf, texto, variante))
                detalhes.append(f'{f.name}\t{variante}\t{texto}\t{conf:.3f}')
        valido, conf, texto, nome = escolher(opcoes)
        linhas.append(f'{f.name}\t{texto or "SEM_TEXTO"}\t{nome}\t{valido}\t{time.perf_counter()-inicio:.3f}')
    (saida / f'{motor}.txt').write_text('imagem\ttexto\tvariante\tformato_valido\tsegundos\n' + '\n'.join(linhas) + '\n', encoding='utf-8')
    (saida / f'{motor}_variantes.txt').write_text('imagem\tvariante\ttexto\tconfianca\n' + '\n'.join(detalhes) + '\n', encoding='utf-8')
