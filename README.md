# Segmentação de placas veiculares e comparação de OCR

Atividade de Processamento de Imagens. Dataset fornecido em aula (20 imagens).

## Instalação
Python 3.10 ou 3.11 recomendado. Instale o aplicativo Tesseract OCR separadamente e adicione-o ao PATH. No Windows, se necessário, configure no PowerShell `$env:TESSERACT_CMD = 'C:\Program Files\Tesseract-OCR\tesseract.exe'`.

```bash
pip install -r requirements.txt
python pipeline_tesseract.py
python pipeline_easyocr.py
python comparar.py
```
EasyOCR baixa seus modelos na primeira execução; requer internet nessa etapa.

## Método
Inspirado nos exemplos 02, 05, 09, 10 e placa_automatica das aulas. A segmentação usa a faixa azul Mercosul em HSV, fechamento morfológico e retângulos rotacionados; quando não há candidato, usa Canny, dilatação e contornos quadrilaterais. A perspectiva é corrigida para 600 x 220 pixels. A faixa de caracteres recebe CLAHE, Otsu e limiarização adaptativa. Ambos os motores recebem as mesmas variantes. A seleção prioriza formato brasileiro válido e depois confiança interna do motor, sem corrigir caracteres artificialmente.

## Estrutura
- dataset/: imagens originais
- processamento.py: segmentação e pré-processamento compartilhados
- executar.py: execução dos motores e exportação dos resultados
- pipeline_tesseract.py e pipeline_easyocr.py: pontos de entrada
- resultados/: arquivos TXT e imagens intermediárias por veículo
- comparar.py: resumo de formatos válidos e tempo

## Resultados e limitações
Tesseract executado nas 20 imagens: 6 retornos com formato válido. Formato válido não significa reconhecimento correto. A segmentação heurística apresenta recortes incorretos e caracteres cortados; portanto o pipeline ainda precisa de refinamento. EasyOCR não foi executado no ambiente de preparação por ausência da biblioteca e indisponibilidade de rede para instalação. Execute localmente para gerar easyocr.txt e easyocr_variantes.txt. Não há comparação conclusiva até essa execução e conferência manual dos textos contra as imagens originais. O tempo inclui segmentação e OCR, mas não inicialização dos modelos. Confianças dos motores não são diretamente comparáveis.

Antes de publicar, confira os resultados e a autorização para disponibilizar as imagens do dataset em repositório público.
