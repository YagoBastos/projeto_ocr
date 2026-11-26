import csv
from processamento import BASE
for motor in ('tesseract','easyocr'):
    p=BASE/'resultados'/f'{motor}.txt'
    if not p.exists():
        print(motor,': execução pendente'); continue
    with p.open(encoding='utf-8') as f: linhas=list(csv.DictReader(f,delimiter='\t'))
    print(motor, 'imagens:',len(linhas),'formatos válidos:',sum(x['formato_valido']=='True' for x in linhas))
    print('Tempo total (s):',sum(float(x['segundos']) for x in linhas if x.get('segundos') not in (None,'-')))
