import csv
from executar import executar
from processamento import BASE


def comparar():
    print('\n--- COMPARAÇÃO DOS RESULTADOS ---')

    for motor in ('tesseract', 'easyocr'):
        arquivo = BASE / 'resultados' / f'{motor}.txt'

        with arquivo.open(encoding='utf-8') as f:
            linhas = list(csv.DictReader(f, delimiter='\t'))

        validos = sum(x['formato_valido'] == 'True' for x in linhas)
        tempo = sum(float(x['segundos']) for x in linhas
                    if x.get('segundos') not in (None, '-'))

        print(f'\n{motor.upper()}')
        print(f'Imagens: {len(linhas)}')
        print(f'Formatos válidos: {validos}')
        print(f'Tempo total: {tempo:.3f} segundos')


if __name__ == '__main__':
    print('Executando Tesseract...')
    executar('tesseract')

    print('Executando EasyOCR...')
    executar('easyocr')

    comparar()
