<!-- revisado: sim -->

## Página 1
Atividade - Hiperparametrização

①. O modelo não aprende: acurácia de teste de
10% (Chute), loss parada em 2.30 e previsão sempre
da mesma classe. A causa é o desaparecimento
do gradiente; Sigmoide em 4 camadas ocultas com
SGD de taxa 0,01
Solução: trocar a ativação das camadas ocultas
por ReLu. Acurácia de teste depois da solução
cerca de 78% (0,7785)

②. A acurácia de teste de 10% e a loss virou
NaN. Pixels de 0 a 255 geram ativações e
gradientes enormes, que fazem o treino divergir.
A normalização mantém as entradas pequenas e
o treino estável.

③. Acurácia de 10%. Todos os neurônios da camada
saem com valor 0, e o gradiente da ReLu em 0
é 0, então a camada não aprende. Além disso,
neurônios iguais recebem gradientes iguais (problema de
simetria). Só o bias da saída muda, e o modelo prevê
sempre a classe mais recente.

④. As duas deram 10%.

- Constante 1: os neurônios são todos idênticos, e
a soma dos pixels gera ativações enormes. A loss
explodiu no primeiro passo (cerca de 2×10^7) e os
neurônios morreram.

## Página 2
Constante -1: as pré-ativações ficam negativas,
a ReLu zera tudo e a camada morre desde o início.

Significado: inicializar com constante não quebra
a simetria e não funciona. É preciso inicialização
aleatória com escala adequada.

⑤ - He-uniform em todas as camadas, 50 épocas
Acurácia de teste e 83,3% com treino cerca de 96%. Melhorou
em relação ao item 1 (78%) por causa das 50 épocas
e da inicialização adequada para ReLu, e já mostra
um pouco de overfitting

⑥ - Dropout de 30%
Teste de 83,5% quase igual ao item 5 mas com
o treino de cerca de 86% (antes 96%). O dropout
reduziu o overfitting aproximando treino e teste

⑦ - Learning rate 0,2
Teste de 83,5% praticamente igual ao item 5. O treino
fica mais instável: a acurácia de validação oscila
e a loss de validação é maior (cerca de 0,71 contra
0,49 no final). O resultado foi igual, mas com treino
menos estável

⑧ - Batch Normalization
Teste de 81,8% um pouco pior que o item 5 com
treino de 100%. O modelo ajusta o treino com mais
facilidade, mas generaliza pior. Aqui o batch
normalization não ajudou

## Página 3
⑨ - Hiperparametros e busca

- Hiperparâmetros e valores
  - Taxa de aprendizado: 0,001/0,01/0,1
  - Nº de camadas ocultas: 1/2/3/4
  - Neurônios por camada: 32/64/128/256
  - Ativação: ReLu / Tanh / Leaky ReLu
  - Otimizador: SGD com momentum / Adam / RMS prop
  - Batch Size: 32/64/128
  - Épocas: 10/30/50 (com early stoping)
  - Dropout: 0/0,2/0,3/0,5
  - Regularização L2: 0/0,001/0,01
  - Inicialização: he-uniform / glorot-uniform / he-normal

Para achar a melhor combinação com os dados de treino
e comparar pela acurácia de validação deixando-o
só pro final
Usar busca aleatória ou KerasTurner/Optuna que
costumam ser mais eficientes que testar todas
Usar early stopping pra cortar combinações ruins
cedo
Depois de achar uma boa região, refina em volta
dela