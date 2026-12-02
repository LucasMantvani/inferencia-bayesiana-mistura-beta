"""
Mistura de Betas — implementação vetorizada em PyTorch (roda na GPU quando houver).

    f(x | p, a, b) = (1 - p) · a · x^(a-1)  +  p · b · (1-x)^(b-1),     0 < x < 1

    componente 0 (peso 1-p): Beta(a, 1)  -> concentra perto de 1 quando a > 1
    componente 1 (peso p)  : Beta(1, b)  -> concentra perto de 0 quando b > 1

CONVENÇÃO DE FORMATO
--------------------
Tudo é "em lote": uma matriz (R, n) guarda R amostras independentes de tamanho n, uma por LINHA.
Uma linha pode ser uma réplica de Monte Carlo, um chute inicial do EM ou uma cadeia do Gibbs.
Os parâmetros são vetores de tamanho R (um valor por linha). Assim, milhares de réplicas
são processadas de uma vez só na placa de vídeo, sem laços em Python sobre réplicas.

PRECISÃO NUMÉRICA
-----------------
Os dados são guardados como LX = log(x) e L1X = log(1 - x), e não como x. A verossimilhança só
depende desses dois logaritmos, e gerá-los diretamente evita o problema de x ficar igual a 1.0
no computador (o que daria log(1 - x) = -infinito) quando a é grande.

Funções principais
------------------
gerar          algoritmo de geração dos dados (Z ~ Bernoulli(p); inversa da FDA de cada componente)
em             algoritmo EM (passos E e M fechados, seção 2.2.2 do relatório)
escore_info    vetor escore e informação observada exata (identidade de Louis, seção 2.2.3)
polir_newton   refina a solução do EM com Newton-Raphson até o escore ficar ~ 0
emv_multiplo   EM com vários chutes + polimento; devolve TODOS os máximos locais encontrados
ic_wald        intervalos de Wald nas escalas logit(p), log(a), log(b)
gibbs          amostrador de Gibbs com dados aumentados (priori Gama conjugada ou LogNormal via
               Metropolis), J cadeias por réplica, R-hat, R-hat ao longo das iterações, ESS, HPD
"""
from __future__ import annotations

import math

import numpy as np
import torch

# Limites numéricos para a e b (evitam overflow quando uma componente fica vazia)
A_MIN, A_MAX = 1e-3, 1e4
P_MIN = 1e-10


# =============================================================================================
# Utilidades
# =============================================================================================
def escolher_dispositivo(preferir_gpu: bool = True) -> torch.device:
    """GPU (CUDA) se existir e for desejada; senão CPU."""
    if preferir_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _col(v: torch.Tensor) -> torch.Tensor:
    """Vetor (R,) -> coluna (R, 1), para multiplicar linha a linha uma matriz (R, n)."""
    return v[:, None]


def _componentes(LX, L1X, p, a, b):
    """Log-densidades ponderadas de cada componente, por observação.
    l0 = log[(1-p) a x^(a-1)]   e   l1 = log[p b (1-x)^(b-1)]      (ambas (R, n))"""
    l0 = _col(torch.log1p(-p) + torch.log(a)) + _col(a - 1) * LX
    l1 = _col(torch.log(p) + torch.log(b)) + _col(b - 1) * L1X
    return l0, l1


def autovalor_min_3x3(M: torch.Tensor) -> torch.Tensor:
    """Menor autovalor de matrizes simétricas 3x3 em lote, pela fórmula fechada (trigonométrica).
    (As rotinas genéricas de autovalores da GPU são lentas e gastam muita memória para milhares de
    matrizes pequenas; a fórmula fechada é exata e instantânea.)"""
    a00, a11, a22 = M[:, 0, 0], M[:, 1, 1], M[:, 2, 2]
    a01, a02, a12 = M[:, 0, 1], M[:, 0, 2], M[:, 1, 2]
    q = (a00 + a11 + a22) / 3
    p1 = a01**2 + a02**2 + a12**2
    p2 = (a00 - q) ** 2 + (a11 - q) ** 2 + (a22 - q) ** 2 + 2 * p1
    pp = torch.sqrt(p2 / 6).clamp_min(1e-300)
    b00, b11, b22 = (a00 - q) / pp, (a11 - q) / pp, (a22 - q) / pp
    b01, b02, b12 = a01 / pp, a02 / pp, a12 / pp
    det = b00 * (b11 * b22 - b12 * b12) - b01 * (b01 * b22 - b12 * b02) + b02 * (b01 * b12 - b11 * b02)
    phi = torch.acos((det / 2).clamp(-1, 1)) / 3
    menor = q + 2 * pp * torch.cos(phi + 2 * math.pi / 3)
    diag_min = torch.minimum(torch.minimum(a00, a11), a22)
    return torch.where(p2 > 1e-24 * (q * q + 1e-300), menor, diag_min)


def inversa_3x3(M: torch.Tensor) -> torch.Tensor:
    """Inversa de matrizes 3x3 em lote pela matriz adjunta (cofatores) / determinante."""
    m = M
    c00 = m[:, 1, 1] * m[:, 2, 2] - m[:, 1, 2] * m[:, 2, 1]
    c01 = m[:, 0, 2] * m[:, 2, 1] - m[:, 0, 1] * m[:, 2, 2]
    c02 = m[:, 0, 1] * m[:, 1, 2] - m[:, 0, 2] * m[:, 1, 1]
    c10 = m[:, 1, 2] * m[:, 2, 0] - m[:, 1, 0] * m[:, 2, 2]
    c11 = m[:, 0, 0] * m[:, 2, 2] - m[:, 0, 2] * m[:, 2, 0]
    c12 = m[:, 0, 2] * m[:, 1, 0] - m[:, 0, 0] * m[:, 1, 2]
    c20 = m[:, 1, 0] * m[:, 2, 1] - m[:, 1, 1] * m[:, 2, 0]
    c21 = m[:, 0, 1] * m[:, 2, 0] - m[:, 0, 0] * m[:, 2, 1]
    c22 = m[:, 0, 0] * m[:, 1, 1] - m[:, 0, 1] * m[:, 1, 0]
    det = m[:, 0, 0] * c00 + m[:, 0, 1] * c10 + m[:, 0, 2] * c20
    adj = torch.stack([torch.stack([c00, c01, c02], -1), torch.stack([c10, c11, c12], -1),
                       torch.stack([c20, c21, c22], -1)], -2)
    return adj / det[:, None, None]


def loglik(LX, L1X, p, a, b) -> torch.Tensor:
    """Log-verossimilhança observada de cada linha: soma de log f(x_i)  -> (R,)"""
    l0, l1 = _componentes(LX, L1X, p, a, b)
    return torch.logaddexp(l0, l1).sum(1)


def pesos(LX, L1X, p, a, b) -> torch.Tensor:
    """Passo E: w_i = P(Z_i = 1 | x_i, theta)  (equação 2 do relatório) -> (R, n)"""
    l0, l1 = _componentes(LX, L1X, p, a, b)
    return torch.sigmoid(l1 - l0)


# =============================================================================================
# 1. Geração dos dados
# =============================================================================================
def gerar(n: int, p, a, b, dtype=torch.float64):
    """Gera R amostras de tamanho n (R = len(p)); cada linha pode ter parâmetros diferentes.

    Algoritmo (para cada observação):
      1. Z ~ Bernoulli(p)
      2. U ~ Uniforme(0, 1)
      3. se Z = 0:  X = U^(1/a)        (inversa da FDA da Beta(a,1), F(x) = x^a)
         se Z = 1:  X = 1 - U^(1/b)    (inversa da FDA da Beta(1,b), F(x) = 1 - (1-x)^b)
    Na prática calculamos log(X) e log(1-X) direto de log(U), sem perder precisão:
      Z = 0:  log X = log(U)/a,      log(1-X) = log(1 - exp(log X))
      Z = 1:  log(1-X) = log(U)/b,   log X   = log(1 - exp(log(1-X)))
    Devolve LX, L1X (R, n) e Z (R, n) — Z é guardado só para diagnóstico (no ajuste ele é latente).
    """
    R = p.shape[0]
    dev = p.device
    z = torch.rand(R, n, device=dev, dtype=dtype) < _col(p)
    lu = torch.log(torch.rand(R, n, device=dev, dtype=dtype).clamp_min(torch.finfo(dtype).tiny))
    direto = torch.where(z, lu / _col(b), lu / _col(a))          # log X (Z=0) ou log(1-X) (Z=1)
    outro = torch.log(-torch.expm1(direto))                       # o complemento, com precisão
    LX = torch.where(z, outro, direto)
    L1X = torch.where(z, direto, outro)
    return LX, L1X, z


# =============================================================================================
# 2. Algoritmo EM
# =============================================================================================
def em(LX, L1X, p, a, b, iters: int = 400, p_fixo: bool = False):
    """Algoritmo EM em lote. Cada linha evolui de forma independente.

    Passo E: w_i = P(Z_i = 1 | x_i, theta)
    Passo M (fechado):
        p = média(w)
        a = - soma(1 - w) / soma((1 - w) log x)
        b = - soma(w) / soma(w log(1 - x))
    Rodamos um número fixo de iterações (sem testar convergência a cada passo, o que forçaria a GPU
    a esperar); quem garante a convergência fina é o polimento de Newton logo depois.
    p_fixo=True mantém p constante (usado para a verossimilhança PERFILADA em p).
    """
    n = LX.shape[1]
    for _ in range(iters):
        w = pesos(LX, L1X, p, a, b)
        sw = w.sum(1)
        if not p_fixo:
            p = (sw / n).clamp(P_MIN, 1 - P_MIN)
        # Quando o EM caminha para a FRONTEIRA (p -> 0 ou 1), uma componente fica sem observações
        # (todos os w = 0 ou todos = 1). Em float32, 1 - P_MIN arredonda para 1 e a atualização vira 0/0.
        # Nesse caso a componente vazia não tem informação: mantemos o valor anterior de a (ou b).
        num_a, den_a = n - sw, -((1 - w) * LX).sum(1)
        num_b, den_b = sw, -(w * L1X).sum(1)
        a = torch.where((den_a > 0) & (num_a > 0), num_a / den_a, a).clamp(A_MIN, A_MAX)
        b = torch.where((den_b > 0) & (num_b > 0), num_b / den_b, b).clamp(A_MIN, A_MAX)
    return p, a, b


# =============================================================================================
# 3. Escore e informação observada (identidade de Louis)
# =============================================================================================
def escore_info(LX, L1X, p, a, b):
    """Escore U(theta) e informação observada I_O(theta) EXATA em qualquer theta (não só no EMV).

    Louis (1982):  I_O = E[-H_c | x] - Var[S_c | x]
      E[-H_c | x] = diag( sum w / p^2 + sum(1-w) / (1-p)^2 ,  sum(1-w) / a^2 ,  sum w / b^2 )
      Var[S_c | x] = sum_i w_i (1 - w_i) d_i d_i^T,
      d_i = ( 1/(p(1-p)) ,  -(1/a + log x_i) ,  1/b + log(1 - x_i) )
    (No EMV, sum w = n p e a matriz E[-H_c|x] coincide com n I_c(theta) do relatório.)
    Devolve escore (R,3), informação (R,3,3) e log-verossimilhança (R,).
    """
    n = LX.shape[1]
    l0, l1 = _componentes(LX, L1X, p, a, b)
    ll = torch.logaddexp(l0, l1).sum(1)
    w = torch.sigmoid(l1 - l0)
    sw = w.sum(1)
    da = -(1 / _col(a) + LX)
    db = 1 / _col(b) + L1X
    g = torch.stack([sw / p - (n - sw) / (1 - p),
                     -((1 - w) * da).sum(1),             # = sum (1-w)(1/a + log x)
                     (w * db).sum(1)], -1)
    v = w * (1 - w)
    c = 1 / (p * (1 - p))
    Sv, Sva, Svb = v.sum(1), (v * da).sum(1), (v * db).sum(1)
    Svaa, Svbb, Svab = (v * da * da).sum(1), (v * db * db).sum(1), (v * da * db).sum(1)
    I = torch.zeros(p.shape[0], 3, 3, dtype=p.dtype, device=p.device)
    I[:, 0, 0] = sw / p**2 + (n - sw) / (1 - p) ** 2 - c * c * Sv
    I[:, 1, 1] = (n - sw) / a**2 - Svaa
    I[:, 2, 2] = sw / b**2 - Svbb
    I[:, 0, 1] = I[:, 1, 0] = -c * Sva
    I[:, 0, 2] = I[:, 2, 0] = -c * Svb
    I[:, 1, 2] = I[:, 2, 1] = -Svab
    return g, I, ll


def _para_eta(p, a, b):
    """theta -> eta = (logit p, log a, log b): escala sem restrições."""
    return torch.stack([torch.log(p) - torch.log1p(-p), torch.log(a), torch.log(b)], -1)


def _de_eta(eta):
    p = torch.sigmoid(eta[:, 0]).clamp(P_MIN, 1 - P_MIN)
    return p, torch.exp(eta[:, 1]).clamp(A_MIN, A_MAX), torch.exp(eta[:, 2]).clamp(A_MIN, A_MAX)


def polir_newton(LX, L1X, p, a, b, passos: int = 25):
    """Newton-Raphson amortecido em eta = (logit p, log a, log b), com busca linear.

    A cada passo: direção de Newton (com regularização de Levenberg se a Hessiana não for negativa
    definida), testamos tamanhos de passo 1, 1/2, ..., 1/64 e 0, e ficamos com o que mais aumenta a
    log-verossimilhança. Como o passo 0 está entre as opções, a verossimilhança nunca diminui.
    Devolve p, a, b, log-verossimilhança, norma do escore em eta e o menor autovalor de I_O(theta)
    (> 0 indica máximo local estrito).
    """
    passos_teste = torch.tensor([1, .5, .25, .125, .0625, .03125, .015625, 0.0], dtype=p.dtype, device=p.device)
    for _ in range(passos):
        g, I, ll = escore_info(LX, L1X, p, a, b)
        J = torch.stack([p * (1 - p), a, b], -1)                          # d theta / d eta
        J2 = torch.stack([p * (1 - p) * (1 - 2 * p), a, b], -1)           # d2 theta / d eta2
        g_eta = g * J
        H_eta = -I * J[:, :, None] * J[:, None, :] + torch.diag_embed(g * J2)
        A = -H_eta                                                       # deve ser positiva definida
        lam_min = autovalor_min_3x3(A)
        reg = torch.clamp(-lam_min, min=0) * 1.5 + 1e-8
        A = A + reg[:, None, None] * torch.eye(3, dtype=p.dtype, device=p.device)
        delta = (inversa_3x3(A) @ g_eta[..., None])[..., 0].clamp(-3, 3)
        eta = _para_eta(p, a, b)
        melhor_ll, melhor_eta = ll.clone(), eta.clone()
        for s in passos_teste[:-1]:
            cand = eta + s * delta
            pc, ac, bc = _de_eta(cand)
            llc = loglik(LX, L1X, pc, ac, bc)
            ok = torch.isfinite(llc) & (llc > melhor_ll)
            melhor_ll = torch.where(ok, llc, melhor_ll)
            melhor_eta = torch.where(ok[:, None], cand, melhor_eta)
        p, a, b = _de_eta(melhor_eta)
    g, I, ll = escore_info(LX, L1X, p, a, b)
    J = torch.stack([p * (1 - p), a, b], -1)
    gnorm = (g * J).abs().amax(1)
    lam = autovalor_min_3x3(I)
    return p, a, b, ll, gnorm, lam


def chutes_iniciais(LX, L1X):
    """Chutes iniciais: grade p0 em {0,2; 0,5; 0,8} x a0, b0 em {0,5; 2; 5}  (27 chutes)
    + 1 chute pela partição da amostra em torno de 0,5 (como descrito no relatório):
      p0 = fração de x < 0,5;  a0 = EMV da Beta(a,1) nos x > 0,5;  b0 = EMV da Beta(1,b) nos x < 0,5.
    Devolve tensores (R, K) com K = 28."""
    R = LX.shape[0]
    dev, dt = LX.device, LX.dtype
    grade = torch.tensor([(p0, a0, b0) for p0 in (0.2, 0.5, 0.8) for a0 in (0.5, 2.0, 5.0) for b0 in (0.5, 2.0, 5.0)],
                         dtype=dt, device=dev)                            # (27, 3)
    acima = LX > math.log(0.5)
    n_ab = (~acima).sum(1).to(dt)
    n_ac = acima.sum(1).to(dt)
    p0 = (n_ab / LX.shape[1]).clamp(0.05, 0.95)
    a0 = (n_ac / -(LX * acima).sum(1).clamp_max(-1e-12)).clamp(0.2, 50)
    b0 = (n_ab / -(L1X * ~acima).sum(1).clamp_max(-1e-12)).clamp(0.2, 50)
    P = torch.cat([grade[:, 0].expand(R, -1), p0[:, None]], 1)
    A = torch.cat([grade[:, 1].expand(R, -1), a0[:, None]], 1)
    B = torch.cat([grade[:, 2].expand(R, -1), b0[:, None]], 1)
    return P, A, B


def emv_multiplo(LX, L1X, iters_em: int = 400, passos_newton: int = 25, max_elementos: int = 8_000_000,
                 dtype_em=torch.float32):
    """EMV com múltiplos chutes: EM + polimento de Newton a partir de CADA um dos K = 28 chutes.

    Devolve
      melhor: dict com p, a, b, ll, gnorm, lam_min do chute de maior log-verossimilhança  (R,)
      todos : tensor (R, K, 6) com [p, a, b, ll, gnorm, lam_min] de cada chute — é com ele que
              identificamos os diferentes máximos locais (os "modos") de cada amostra.
    Processa em blocos para caber na memória da GPU (no máximo max_elementos = linhas x n por bloco).
    Eficiência: as iterações do EM (muitas e baratas) rodam em precisão simples (float32, ~30x mais
    rápido em placas de vídeo comuns); o polimento de Newton, que define a resposta final, roda em
    precisão dupla (float64).
    """
    R, n = LX.shape
    P0, A0, B0 = chutes_iniciais(LX, L1X)
    K = P0.shape[1]
    bloco = max(1, max_elementos // (K * n))
    saida = []
    for i in range(0, R, bloco):
        sl = slice(i, i + bloco)
        r = LX[sl].shape[0]
        lx = LX[sl].repeat_interleave(K, 0)
        l1x = L1X[sl].repeat_interleave(K, 0)
        p, a, b = em(lx.to(dtype_em), l1x.to(dtype_em), *(v[sl].reshape(-1).to(dtype_em) for v in (P0, A0, B0)),
                     iters=iters_em)
        p, a, b = (v.to(LX.dtype) for v in (p, a, b))
        p, a, b, ll, gn, lam = polir_newton(lx, l1x, p, a, b, passos=passos_newton)
        ll = torch.where(torch.isfinite(ll), ll, torch.full_like(ll, -torch.inf))
        saida.append(torch.stack([p, a, b, ll, gn, lam], -1).reshape(r, K, 6))
        del lx, l1x
    _liberar()
    todos = torch.cat(saida, 0)
    k = todos[:, :, 3].argmax(1)
    m = todos[torch.arange(R, device=LX.device), k]
    melhor = dict(p=m[:, 0], a=m[:, 1], b=m[:, 2], ll=m[:, 3], gnorm=m[:, 4], lam_min=m[:, 5])
    return melhor, todos


def ic_wald(LX, L1X, p, a, b, nivel: float = 0.95):
    """IC de Wald a partir de I_O(theta_hat)^{-1}, construídos em logit(p), log(a), log(b) (método delta)
    e levados de volta — assim os limites sempre respeitam 0 < p < 1 e a, b > 0.
    'ok' = False quando I_O não é positiva definida (a matriz não pode ser invertida como covariância)."""
    z = torch.distributions.Normal(0., 1.).icdf(torch.tensor(0.5 + nivel / 2)).item()
    _, I, _ = escore_info(LX, L1X, p, a, b)
    lam = autovalor_min_3x3(I)
    ok = lam > 0
    eye = torch.eye(3, dtype=p.dtype, device=p.device)
    V = inversa_3x3(torch.where(ok[:, None, None], I, eye))
    se_th = torch.sqrt(torch.diagonal(V, dim1=1, dim2=2).clamp_min(0))
    se_eta = se_th / torch.stack([p * (1 - p), a, b], -1)                 # método delta
    eta = _para_eta(p, a, b)
    lo, hi = eta - z * se_eta, eta + z * se_eta
    lo_t = torch.stack([torch.sigmoid(lo[:, 0]), torch.exp(lo[:, 1]), torch.exp(lo[:, 2])], -1)
    hi_t = torch.stack([torch.sigmoid(hi[:, 0]), torch.exp(hi[:, 1]), torch.exp(hi[:, 2])], -1)
    nan = torch.full_like(lo_t, float("nan"))
    return dict(lo=torch.where(ok[:, None], lo_t, nan), hi=torch.where(ok[:, None], hi_t, nan),
                se=torch.where(ok[:, None], se_th, nan), ok=ok)


# =============================================================================================
# 4. Amostrador de Gibbs
# =============================================================================================
def _amostra_gama(forma, taxa=1.0):
    """Gama(forma, taxa) na GPU (torch._standard_gamma usa o gerador global do torch)."""
    return torch._standard_gamma(forma) / taxa


def _passo_lognormal(u_atual, k, t, mu, sigma):
    """Atualiza u = log(a) quando a ~ LogNormal(mu, sigma) — não há conjugação.

    Condicional completa (na escala u = log a; o jacobiano cancela o 1/a da densidade lognormal):
        log pi(u | ...) = k·u - t·e^u - (u - mu)^2 / (2 sigma^2) + const
    com k = nº de observações na componente e t = -soma(log x) delas. Essa função é CÔNCAVA em u,
    então a aproximação de Laplace (Normal centrada na moda) é excelente. Usamos Metropolis-Hastings
    com proposta independente N(moda, 1,2^2 / curvatura): a taxa de aceitação costuma ficar > 90%.
    """
    def g(u):
        return k * u - t * torch.exp(u) - (u - mu) ** 2 / (2 * sigma**2)

    m = u_atual.clone()
    for _ in range(6):                                            # Newton para achar a moda
        d1 = k - t * torch.exp(m) - (m - mu) / sigma**2
        d2 = -t * torch.exp(m) - 1 / sigma**2
        m = m - (d1 / d2).clamp(-3, 3)
    sd = 1.2 / torch.sqrt(t * torch.exp(m) + 1 / sigma**2)
    prop = m + sd * torch.randn_like(m)
    logq = lambda u: -0.5 * ((u - m) / sd) ** 2
    log_alfa = g(prop) - g(u_atual) - logq(prop) + logq(u_atual)
    aceita = torch.log(torch.rand_like(m)) < log_alfa
    return torch.where(aceita, prop, u_atual), aceita


def gibbs(LX, L1X, p0, a0, b0, J: int = 4, burn: int = 1000, keep: int = 2000,
          priori: dict | None = None, n_traco: int = 0, a_cada: int = 50, dtype=torch.float32):
    """Gibbs com dados aumentados para R réplicas x J cadeias ao mesmo tempo (linhas = r*J + j).

    Cada iteração (seção 2.2.5 do relatório):
      1. w_i = P(Z_i = 1 | x_i, theta)
      2. Z_i ~ Bernoulli(w_i);   s = soma Z_i,  t_a = -soma (1-Z_i) log x_i,  t_b = -soma Z_i log(1-x_i)
      3. p ~ Beta(1 + s, 1 + n - s)
         a ~ Gama(alfa_a + n - s, beta_a + t_a)   (priori Gama)  ou  passo de Metropolis (priori LogNormal)
         b ~ Gama(alfa_b + s, beta_b + t_b)

    p0, a0, b0: valores iniciais, vetores de tamanho R*J.
    priori: {"tipo": "gama", "alfa": 1, "beta": 0.1}  ou  {"tipo": "lognormal", "mu": 0, "sigma": 1}
            (a mesma para a e b; p ~ Uniforme(0,1) sempre).
    Guarda as 'keep' iterações pós-aquecimento em float32 e, de 'a_cada' em 'a_cada' iterações
    (desde a 1ª), o R-hat acumulado de todas as réplicas — é a "convergência ao longo do tempo".
    n_traco: quantas réplicas (as primeiras) guardam a cadeia inteira, aquecimento incluído.
    """
    priori = priori or {"tipo": "gama", "alfa": 1.0, "beta": 0.1}
    R = LX.shape[0]
    n = LX.shape[1]
    lx = LX.to(dtype).repeat_interleave(J, 0)
    l1x = L1X.to(dtype).repeat_interleave(J, 0)
    p, a, b = (v.to(dtype).clone() for v in (p0, a0, b0))
    B = R * J
    total = burn + keep
    amostras = torch.empty(keep, 3, B, dtype=torch.float32, device=LX.device)
    traco = torch.empty(total, 3, n_traco * J, dtype=torch.float32, device=LX.device) if n_traco else None
    s1 = torch.zeros(3, B, dtype=torch.float64, device=LX.device)        # somas acumuladas (R-hat em t)
    s2 = torch.zeros_like(s1)
    pontos, rhat_t = [], []
    aceites = torch.zeros(2, dtype=torch.float64, device=LX.device)
    um = torch.ones((), dtype=dtype, device=LX.device)
    for t in range(total):
        w = pesos(lx, l1x, p, a, b)
        z = torch.rand_like(w) < w
        s = z.sum(1).to(dtype)
        ta = -(lx * ~z).sum(1)
        tb = -(l1x * z).sum(1)
        g1, g2 = _amostra_gama(um + s), _amostra_gama(um + n - s)
        p = (g1 / (g1 + g2)).clamp(P_MIN, 1 - P_MIN)
        if priori["tipo"] == "gama":
            a = _amostra_gama(priori["alfa"] + n - s, priori["beta"] + ta).clamp(A_MIN, A_MAX)
            b = _amostra_gama(priori["alfa"] + s, priori["beta"] + tb).clamp(A_MIN, A_MAX)
        else:
            ua, ok_a = _passo_lognormal(torch.log(a), n - s, ta, priori["mu"], priori["sigma"])
            ub, ok_b = _passo_lognormal(torch.log(b), s, tb, priori["mu"], priori["sigma"])
            a, b = torch.exp(ua).clamp(A_MIN, A_MAX), torch.exp(ub).clamp(A_MIN, A_MAX)
            if t >= burn:
                aceites += torch.stack([ok_a.double().mean(), ok_b.double().mean()])
        th = torch.stack([p, a, b]).double()
        s1 += th
        s2 += th * th
        if traco is not None:
            traco[t] = th[:, : n_traco * J].float()
        if t >= burn:
            amostras[t - burn] = th.float()
        if (t + 1) % a_cada == 0:
            pontos.append(t + 1)
            rhat_t.append(_rhat_de_somas(s1, s2, t + 1, R, J))
    del lx, l1x
    _liberar()
    out = resumir_cadeias(amostras, R, J)
    out["rhat_tempo"] = torch.stack(rhat_t)            # (n_pontos, 3, R)
    out["iter_tempo"] = np.array(pontos)
    out["traco"] = traco
    if priori["tipo"] != "gama":
        out["aceitacao"] = (aceites / keep).cpu().numpy()
    return out


def _liberar():
    """Devolve ao driver a memória que o PyTorch guardou em cache. Em placas de 4-6 GB no Windows isso evita
    que a fase seguinte "transborde" para a memória RAM compartilhada, o que deixa tudo várias vezes mais lento."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _rhat_de_somas(s1, s2, N, R, J):
    """R-hat de Gelman-Rubin usando só somas acumuladas (sem guardar as amostras)."""
    m = (s1 / N).reshape(3, R, J)
    v = ((s2 - N * (s1 / N) ** 2) / (N - 1)).reshape(3, R, J).clamp_min(1e-300)
    W = v.mean(2)
    Bn = N * m.var(2, correction=1)
    return torch.sqrt(((N - 1) / N * W + Bn / N) / W).float()


def rhat(cad: torch.Tensor) -> torch.Tensor:
    """R-hat (fórmula do relatório). cad: (N iterações, J cadeias, ...) -> (...)"""
    N = cad.shape[0]
    m = cad.mean(0)
    W = cad.var(0, correction=1).mean(0).clamp_min(1e-30)
    Bn = N * m.var(0, correction=1)
    return torch.sqrt(((N - 1) / N * W + Bn / N) / W)


def ess(cad: torch.Tensor) -> torch.Tensor:
    """Tamanho efetivo (soma sobre as cadeias), autocorrelação via FFT e truncamento de Geyer
    (soma pares rho_2k + rho_2k+1 até o primeiro par negativo). cad: (N, J, C) -> (C,)"""
    N, J, C = cad.shape
    x = cad - cad.mean(0, keepdim=True)
    f = torch.fft.rfft(x, n=2 * N, dim=0)
    ac = torch.fft.irfft(f * f.conj(), n=2 * N, dim=0)[:N]
    rho = ac / ac[:1].clamp_min(1e-30)
    M = (N - 1) // 2
    pares = rho[0:2 * M:2] + rho[1:2 * M:2]                              # (M, J, C)
    positivo = torch.cumprod((pares > 0).to(rho.dtype), 0)              # 1 até o primeiro par negativo
    tau = -1 + 2 * (pares * positivo).sum(0)
    return (N / tau.clamp_min(1e-3)).sum(0)


def resumir_cadeias(amostras: torch.Tensor, R: int, J: int, nivel: float = 0.95, bloco: int = 500):
    """A partir das amostras (keep, 3, R*J): média, mediana, quantis 2,5%/97,5%, HPD, R-hat, split-R-hat, ESS.
    Processa em blocos de réplicas para não estourar a memória."""
    keep = amostras.shape[0]
    res = {k: [] for k in ("media", "mediana", "q_lo", "q_hi", "hpd_lo", "hpd_hi", "rhat", "rhat_split", "ess", "dp")}
    a_lo, a_hi = (1 - nivel) / 2, 1 - (1 - nivel) / 2
    for i in range(0, R, bloco):
        r = min(bloco, R - i)
        c = amostras[:, :, i * J:(i + r) * J].reshape(keep, 3, r, J).permute(0, 3, 1, 2)   # (N, J, 3, r)
        c64 = c.double()
        res["rhat"].append(rhat(c64))
        meio = keep // 2
        sp = torch.cat([c64[:meio], c64[meio:2 * meio]], 1)                                # 2J meias-cadeias
        res["rhat_split"].append(rhat(sp))
        res["ess"].append(ess(c.reshape(keep, J, -1)).reshape(3, r))
        pool = c.reshape(keep * J, 3, r)
        res["media"].append(pool.double().mean(0))
        res["dp"].append(pool.double().std(0))
        srt = pool.sort(0).values
        M = srt.shape[0]
        res["mediana"].append(srt[M // 2].double())
        res["q_lo"].append(srt[int(a_lo * (M - 1))].double())
        res["q_hi"].append(srt[int(math.ceil(a_hi * (M - 1)))].double())
        Kh = int(math.floor(nivel * M))
        larg = srt[Kh:] - srt[:M - Kh]                                                       # janelas
        j = larg.argmin(0)
        res["hpd_lo"].append(torch.gather(srt, 0, j[None]).squeeze(0).double())
        res["hpd_hi"].append(torch.gather(srt, 0, (j + Kh)[None]).squeeze(0).double())
    return {k: torch.cat(v, 1) for k, v in res.items()}                                     # (3, R)


# =============================================================================================
# 5. Quantidades teóricas (para entender ONDE e POR QUE a estimação falha)
# =============================================================================================
def informacao_fisher_mc(p, a, b, m: int = 200_000, bloco: int = 20):
    """Informação de Fisher esperada por observação, I(theta) = E[ U_1 U_1^T ], estimada por Monte Carlo
    com m observações para cada theta da lista (vetores p, a, b de tamanho G). Devolve (G, 3, 3)."""
    G = p.shape[0]
    saida = []
    for i in range(0, G, bloco):
        sl = slice(i, i + bloco)
        LX, L1X, _ = gerar(m, p[sl], a[sl], b[sl])
        w = pesos(LX, L1X, p[sl], a[sl], b[sl])
        u = torch.stack([w / _col(p[sl]) - (1 - w) / _col(1 - p[sl]),
                         (1 - w) * (1 / _col(a[sl]) + LX),
                         w * (1 / _col(b[sl]) + L1X)], -1)                             # (g, m, 3)
        saida.append(torch.einsum("gmi,gmj->gij", u, u) / m)
    return torch.cat(saida, 0)


def perfil_p(LX, L1X, grade_p, iters: int = 300, passos_newton: int = 0):
    """Log-verossimilhança PERFILADA em p:  l_P(p) = max_{a,b} l(p, a, b), para cada p da grade.
    Para cada amostra (linha de LX) e cada p, roda o EM com p fixo a partir de 9 chutes (a0, b0) e fica
    com o maior valor. Devolve (R, G)."""
    R, n = LX.shape
    G = grade_p.shape[0]
    chutes = [(a0, b0) for a0 in (0.5, 2.0, 6.0) for b0 in (0.5, 2.0, 6.0)]
    melhor = torch.full((R, G), -torch.inf, dtype=LX.dtype, device=LX.device)
    for a0, b0 in chutes:
        lx = LX.repeat_interleave(G, 0)
        l1x = L1X.repeat_interleave(G, 0)
        pp = grade_p.repeat(R)
        aa = torch.full_like(pp, a0)
        bb = torch.full_like(pp, b0)
        _, aa, bb = em(lx, l1x, pp, aa, bb, iters=iters, p_fixo=True)
        ll = loglik(lx, l1x, pp, aa, bb).reshape(R, G)
        melhor = torch.maximum(melhor, torch.where(torch.isfinite(ll), ll, melhor))
    return melhor


def densidade(x, p, a, b):
    """f(x | p, a, b) em NumPy, para gráficos."""
    x = np.asarray(x, float)
    return (1 - p) * a * x ** (a - 1) + p * b * (1 - x) ** (b - 1)
