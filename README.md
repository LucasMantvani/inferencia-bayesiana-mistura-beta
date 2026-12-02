# Inferência Bayesiana — mistura de Betas

Estudo de simulação para o modelo

$$f(x \mid p, a, b) = (1-p)\,a\,x^{a-1} + p\,b\,(1-x)^{b-1}, \qquad 0 < x < 1,$$

isto é, a mistura $(1-p)\,\mathrm{Beta}(a,1) + p\,\mathrm{Beta}(1,b)$.

## Conteúdo

```
simulacao/
  simulacao_simples.ipynb      notebook do estudo de simulação (já executado, com saídas)
  mistura_torch.py             funções numéricas: geração, EM, IC de Wald, amostrador de Gibbs, R-hat
  resultados_simples/
    cenarios.png               os três cenários: densidade teórica × amostra simulada
    vies.png                   viés por cenário, parâmetro e n
    eqm.png                    EQM por cenário, parâmetro e n (escala log)
    cobertura.png              probabilidade de cobertura dos intervalos de 95%
    resultados_simulacao_simples.xlsx   todas as medidas em tabela
```

## Desenho do estudo

- **Algoritmo de geração:** $Z_i \sim \text{Bernoulli}(p)$, $U_i \sim U(0,1)$; $X_i = U_i^{1/a}$ se $Z_i = 0$ e
  $X_i = 1 - U_i^{1/b}$ se $Z_i = 1$ (inversão da FDA de cada componente).
- **Cenários:**

  | formato | $p$ | $a$ | $b$ |
  |---|---|---|---|
  | U | 0,5 | 0,5 | 0,5 |
  | J | 0,3 | 2 | 0,5 |
  | quase plano | 0,5 | 1,5 | 1,5 |

- **Réplicas:** $S = 1000$ para cada $n \in \{25, 50, 100, 200, 400\}$.
- **Estimadores:**
  - EMV via algoritmo EM (28 chutes iniciais + refinamento de Newton), com IC de Wald de 95%.
  - Bayesiano: $p \sim U(0,1)$, $a, b \sim \text{Gama}(1;\,0{,}1)$ independentes; amostrador de Gibbs com dados
    aumentados (4 cadeias, 1000 de aquecimento, 2000 guardadas); média a posteriori e intervalo de credibilidade de 95%.
- **Medidas:** média das estimativas, viés, EQM e probabilidade de cobertura.

## Como rodar

```bash
pip install -r requirements.txt
# GPU (opcional, recomendado): pip install torch --index-url https://download.pytorch.org/whl/cu128
jupyter notebook simulacao/simulacao_simples.ipynb
```

Leva cerca de 5 minutos numa GPU de notebook (RTX 3050); sem GPU roda na CPU, mais devagar.
No Windows, o `import torch` precisa vir antes de numpy/pandas (o notebook já está assim).
