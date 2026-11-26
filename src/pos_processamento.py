import re
from collections import Counter
ALFABETO='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
PADRAO=re.compile(r'^[A-Z]{3}[0-9][A-Z][0-9]{2}$')

def limpar(texto): return re.sub('[^A-Z0-9]','',texto.upper())
def valido(texto): return bool(PADRAO.fullmatch(texto))
def escolher(tentativas):
    contagem=Counter(limpar(t['bruto']) for t in tentativas)
    return max(tentativas,key=lambda t:(valido(limpar(t['bruto'])), -abs(len(limpar(t['bruto']))-7), contagem[limpar(t['bruto'])],t['confianca']))

def distancia(a,b):
    linha=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        nova=[i]
        for j,y in enumerate(b,1): nova.append(min(nova[-1]+1,linha[j]+1,linha[j-1]+(x!=y)))
        linha=nova
    return linha[-1]
