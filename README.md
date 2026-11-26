# Reconhecimento de placas veiculares com OCR

Projeto acadêmico de Engenharia da Computação — UNISAL, desenvolvido para a disciplina de Computação Gráfica e Processamento Digital de Imagens, com base na Aula 9 do professor Gustavo Ferreira Palma.

## Objetivo

Detectar e extrair placas veiculares de imagens e comparar o reconhecimento de caracteres utilizando Tesseract OCR e EasyOCR. Os dois motores recebem as mesmas variantes de pré-processamento, permitindo comparar seus resultados sobre uma base comum.

O dataset fornecido na atividade contém 20 imagens de veículos com placas do padrão Mercosul (`LLLNLNN`, em que L é letra e N é número), totalizando 140 caracteres de referência.

## Tecnologias

- Python: implementação do pipeline.
- OpenCV e NumPy: detecção, segmentação e processamento das imagens.
- Tesseract OCR e Pytesseract: reconhecimento de caracteres.
- EasyOCR: reconhecimento de caracteres baseado em redes neurais.
- Expressões regulares: validação do formato das placas.

## Estrutura do projeto

```text
projeto_ocr/
├── dataset/                  # Imagens originais
├── modelos/                  # Informações sobre o modelo de detecção
├── src/
│   ├── deteccao.py
│   ├── segmentacao.py
│   ├── pre_processamento.py
│   ├── ocr_tesseract.py
│   ├── ocr_easyocr.py
│   └── pos_processamento.py
├── resultados/
│   ├── placas_extraidas/
│   ├── placas_processadas/
│   ├── tesseract.txt
│   ├── easyocr.txt
│   └── comparativo.txt
├── gabarito.json             # Referências usadas somente na avaliação
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Funcionamento do pipeline

1. **Carregamento:** leitura das imagens do dataset em ordem numérica.
2. **Detecção:** combinação do Haar Cascade com a identificação da faixa azul das placas Mercosul no espaço de cores HSV. Os candidatos são avaliados por geometria, contraste e apoio do Haar. Na ausência de candidatos pela faixa azul, utiliza-se a maior região detectada pelo Haar, quando disponível.
3. **Segmentação:** extração da região de interesse (ROI) e transformação de perspectiva a partir dos cantos estimados da placa.
4. **Normalização:** redimensionamento proporcional para 600 pixels de largura e tentativa de isolamento da linha de caracteres por componentes conectados. Quando isso não é possível, utiliza-se um recorte proporcional.
5. **Pré-processamento:** geração de variantes da imagem, com borda branca, para facilitar a leitura dos caracteres.
6. **OCR:** execução independente do Tesseract e do EasyOCR sobre as mesmas variantes selecionadas.
7. **Pós-processamento:** conversão para maiúsculas, remoção de caracteres não alfanuméricos e seleção do resultado considerando formato, proximidade de sete caracteres, repetição entre tentativas e confiança do próprio motor.
8. **Avaliação:** geração dos arquivos de texto e comparação com o gabarito após o reconhecimento.

### Modelo de detecção

O projeto utiliza o arquivo `haarcascade_russian_plate_number.xml`, distribuído com o OpenCV. Não é necessário baixar um detector separadamente. Como o modelo não foi treinado especificamente para placas Mercosul, a faixa azul é utilizada como informação complementar. Não é utilizado YOLO.

## Técnicas de pré-processamento

| Técnica | Execução padrão | Modo de testes |
|---|---|---|
| Imagem original normalizada | — | Sim |
| Escala de cinza | Sim | Sim |
| Threshold de Otsu | Sim | Sim |
| Threshold adaptativo | Sim | Sim |
| Gaussian Blur + Otsu | — | Sim |
| CLAHE + Otsu | — | Sim |
| Threshold simples | — | Sim |
| Erosão | — | Sim |
| Dilatação | — | Sim |
| Opening | — | Sim |
| Closing | — | Sim |

Escala de cinza, binarização, Gaussian Blur e operações morfológicas são técnicas abordadas na Aula 9. HSV, CLAHE, componentes conectados, interpolação bicúbica e transformação de perspectiva são recursos complementares utilizados no projeto.

O modo padrão utiliza três variantes em ambos os motores. O modo de testes amplia as combinações, mas não gera métricas individuais por variante; portanto, não é possível afirmar qual delas obteve a maior precisão isoladamente.

## Configuração dos motores OCR

| Configuração | Tesseract | EasyOCR |
|---|---|---|
| Idioma | Inglês (`eng`) | Inglês (`en`) |
| Modo padrão | PSM 7 (linha única), OEM 3 | `recognize()` |
| Modos adicionais de teste | PSM 8 e 13 | `readtext()` |
| Caracteres permitidos | A–Z e 0–9 | A–Z e 0–9 |

O EasyOCR é inicializado uma única vez e reutilizado durante a execução. A seleção dos resultados é independente para cada motor, sem utilizar a resposta de um para corrigir a do outro.

A validação utiliza a expressão regular `^[A-Z]{3}[0-9][A-Z][0-9]{2}$`. Um resultado válido não é necessariamente correto. Não são realizadas substituições automáticas de caracteres nem preenchimento de caracteres ausentes.

## Instalação e execução

Recomenda-se Python 3.11 ou 3.12 e um ambiente virtual dedicado.

### Windows

Instale o Tesseract seguindo as [instruções de instalação](https://tesseract-ocr.github.io/tessdoc/Installation.html), incluindo o idioma inglês, e adicione seu diretório ao PATH do Windows.

Na raiz do projeto, execute no PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Linux (Ubuntu/Debian)

```bash
sudo apt install tesseract-ocr tesseract-ocr-eng python3-venv
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Em ambos os sistemas, confirme a instalação do Tesseract:

```bash
tesseract --version
tesseract --list-langs
```

O idioma `eng` deve estar disponível. Na primeira execução, o EasyOCR pode precisar de acesso à internet para baixar os pesos de seus modelos. Utilize apenas a distribuição `opencv-python-headless` do OpenCV para evitar conflitos entre pacotes.

### Executando o projeto

```bash
python main.py
```

Comandos opcionais:

```bash
python main.py --testar
python main.py --gpu
python main.py --referencias gabarito.json
```

O primeiro amplia os testes de pré-processamento e OCR; o segundo habilita GPU quando compatível com o PyTorch instalado; o terceiro permite indicar um arquivo de referências. Por padrão, o processamento utiliza CPU e o gabarito da raiz do projeto.

## Arquivos de resultados

- `placas_extraidas/`: regiões de interesse extraídas das imagens originais.
- `placas_processadas/`: variantes utilizadas no reconhecimento.
- `tesseract.txt`: nome da imagem e texto reconhecido pelo Tesseract.
- `easyocr.txt`: nome da imagem e texto reconhecido pelo EasyOCR.
- `comparativo.txt`: três colunas com gabarito, Tesseract e EasyOCR, na ordem das imagens.

Os resultados incorretos são mantidos. Falhas são registradas explicitamente. O terminal apresenta contagens, tempos de inicialização e processamento, acerto integral e CER quando o gabarito está disponível.

## Resultados obtidos

Os valores abaixo foram calculados a partir dos arquivos de resultados da versão avaliada, utilizando o gabarito transcrito das imagens. Não correspondem a uma nova execução dos motores.

| Métrica | Tesseract | EasyOCR |
|---|---:|---:|
| Imagens avaliadas | 20 | 20 |
| Placas integralmente corretas | 6 | 7 |
| Taxa de acerto integral | 30% | 35% |
| Resultados com formato válido | 9 | 9 |
| Resultados inválidos (sem falhas) | 9 | 11 |
| Falhas de reconhecimento | 2 | 0 |
| Distância de edição acumulada | 44 | 38 |
| Taxa de erro por caractere (CER) | 31,43% | 27,14% |

A taxa de acerto integral corresponde à quantidade de placas totalmente corretas dividida pelo total de imagens. O CER considera substituições, inserções e exclusões de caracteres, calculadas pela distância de Levenshtein, divididas pelos 140 caracteres de referência. Falhas são consideradas textos vazios no cálculo.

O EasyOCR apresentou uma placa correta a mais e menor CER. Apesar disso, ambos os motores apresentaram dificuldades relevantes. Os tempos de execução não foram preservados nos arquivos avaliados, portanto não é possível estabelecer uma comparação numérica de velocidade para essa execução.

## Limitações e conclusão

A qualidade da detecção e da segmentação influencia diretamente os resultados. Recortes imprecisos podem incluir elementos externos ou cortar caracteres. Sombras, reflexos, baixa resolução, perspectiva e semelhanças entre letras e números também dificultam o reconhecimento.

A geração de uma ROI não garante que a placa tenha sido segmentada corretamente. Não foi estabelecida uma taxa de segmentação correta por inspeção individual nesta avaliação. O gabarito foi transcrito visualmente e pode conter ambiguidades; as métricas dependem de sua exatidão. Ele é utilizado somente após o OCR, sem interferir na seleção dos resultados.

Como o dataset é pequeno e foi utilizado no desenvolvimento e ajuste do pipeline, os resultados não garantem o mesmo desempenho em imagens desconhecidas.

O projeto demonstra as etapas de detecção, segmentação, pré-processamento e reconhecimento óptico de caracteres abordadas na disciplina. A comparação evidencia que a preparação da imagem é importante para ambos os motores e que melhorias na segmentação são uma oportunidade para aumentar a precisão.

## Referências

- PALMA, Gustavo Ferreira. Aula 9 — Computação Gráfica e Processamento Digital de Imagens: Reconhecimento Óptico de Caracteres. UNISAL, 2026. Material e exemplos disponibilizados pelo professor.
- [Documentação do OpenCV](https://docs.opencv.org/)
- [Modelos Haar Cascade do OpenCV](https://github.com/opencv/opencv/tree/4.x/data/haarcascades)
- [Tesseract OCR](https://github.com/tesseract-ocr/tesseract)
- [Pytesseract](https://github.com/madmaze/pytesseract)
- [EasyOCR](https://github.com/JaidedAI/EasyOCR)

Consulte `modelos/README.md` e os termos dos respectivos projetos e modelos para informações de origem e licenciamento.
