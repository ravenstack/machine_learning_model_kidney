# Explicação da Árvore de Decisão para recebimento_transplante

## Estrutura da Árvore

A árvore de decisão funciona dividindo os dados em subconjuntos com base em regras de decisão aplicadas às variáveis. Cada nó interno representa uma decisão baseada em uma variável, e cada folha representa uma previsão final.

## Variáveis Mais Importantes

As variáveis mais importantes para esta árvore de decisão são:

1. **age_at_list_registration**: Importância relativa de 0.7243
2. **cPRA**: Importância relativa de 0.2757
3. **race_Parda**: Importância relativa de 0.0000
4. **race_Negra**: Importância relativa de 0.0000
5. **race_Branca**: Importância relativa de 0.0000

## Como Interpretar a Visualização

Na visualização da árvore:
- Cada nó mostra a condição de decisão, a impureza (gini), o número de amostras e a distribuição das classes
- Os nós em azul representam predominância da classe 'Não'
- Os nós em laranja representam predominância da classe 'Sim'
- A intensidade da cor indica a pureza do nó (quanto mais forte a cor, mais puras são as previsões)

## Exemplo de Interpretação

Para ilustrar como a árvore toma decisões, vamos seguir um caminho da raiz até uma folha:

1. Começamos na raiz da árvore
2. Verificamos se age_at_list_registration <= 18.5000
   - Se SIM: seguimos para o nó da esquerda (nó 1)
   - Se NÃO: seguimos para o nó da direita (nó 8)
3. Verificamos se cPRA <= 10.5000
   - Se SIM: seguimos para o nó da esquerda (nó 2)
   - Se NÃO: seguimos para o nó da direita (nó 5)
4. Verificamos se age_at_list_registration <= 16.5000
   - Se SIM: seguimos para o nó da esquerda (nó 3)
   - Se NÃO: seguimos para o nó da direita (nó 4)

## Limitações

É importante notar que esta árvore tem uma profundidade limitada para facilitar a visualização. Uma árvore mais profunda poderia capturar relações mais complexas, mas seria mais difícil de interpretar visualmente.

A acurácia desta árvore no conjunto de teste é de 72.92%.