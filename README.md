# Cálculo Numérico — UNIFESP

Repositório das atividades práticas da disciplina de **Cálculo Numérico** (Profa. Raquel J. Lobosco, UNIFESP). Cada atividade é um notebook Jupyter/Colab que combina **teoria**, **implementação em Python** (NumPy, SciPy, pandas, Matplotlib) e **interpretação dos resultados**.

Este README funciona como uma pequena literatura matemática do repositório: para cada notebook, resume o problema, os resultados teóricos que o sustentam, o método numérico empregado e as conclusões obtidas.

---

## Sumário

| # | Notebook | Tema | Ferramenta matemática central |
|---|----------|------|-------------------------------|
| 1 | [`atividade_1_calculo_numerico_Caio_Pietro.ipynb`](atividade_1_calculo_numerico_Caio_Pietro.ipynb) | Erros numéricos em biofluidodinâmica | Erros absoluto/relativo, propagação, ponto flutuante |
| 2 | [`Atividade_2_calculo_numerico_Caio_Pietro.ipynb`](Atividade_2_calculo_numerico_Caio_Pietro.ipynb) | Estabilidade e overflow na difusão (Couette) | Esquema explícito FTCS, condição $r\le 1/2$ |
| 3 | [`atividade_5_sistemas_lineares.ipynb`](atividade_5_sistemas_lineares.ipynb) | Sistemas lineares e eliminação de Gauss | Escalonamento, postos, substituição regressiva |
| 4 | [`Atividade_6_gauss_seidel.ipynb`](Atividade_6_gauss_seidel.ipynb) | Método iterativo de Gauss–Seidel | Dominância diagonal, raio espectral |
| 5 | [`Atividade_Interpolacao_Polinomial_Resolvida.ipynb`](Atividade_Interpolacao_Polinomial_Resolvida.ipynb) | Interpolação polinomial | Unicidade, forma de Lagrange, fenômeno de Runge |
| 6 | [`Atividade_Interpolacao_Erros.ipynb`](Atividade_Interpolacao_Erros.ipynb) | Erros em interpolação (barra aquecida) | Splines, nós de Chebyshev, constante de Lebesgue |


## Notação e preliminares

**Normas.** Para $\mathbf{x}\in\mathbb{R}^n$, $\|\mathbf{x}\|_\infty=\max_i |x_i|$. Para $A\in\mathbb{R}^{n\times n}$, $\|A\|_\infty=\max_i\sum_j |a_{ij}|$.

**Erros.** Sendo $x$ o valor de referência e $\tilde{x}$ sua aproximação:

$$E_a=|x-\tilde{x}|,\qquad E_r=\frac{|x-\tilde{x}|}{|x|}\ (x\neq 0),\qquad E_\%=100\,E_r .$$

**Precisão de máquina.** Em ponto flutuante binário, o épsilon de máquina $\varepsilon_{\text{maq}}$ é a menor diferença relativa representável perto de 1:

| Tipo | $\varepsilon_{\text{maq}}$ | Maior valor representável |
|------|-----------------|---------------------------|
| `float32` | $\approx 1{,}19\times10^{-7}$ | $\approx 3{,}4\times10^{38}$ |
| `float64` | $\approx 2{,}22\times10^{-16}$ | $\approx 1{,}8\times10^{308}$ |

---

# 1. Erros numéricos em aplicações de biofluidodinâmica

**Notebook:** `atividade_1_calculo_numerico_Caio_Pietro.ipynb`

## 1.1 Fundamentos

**Truncamento vs. arredondamento.** Para $n$ casas decimais:

- *Truncamento* (descarta os dígitos restantes): $|x-\mathrm{tr}_n(x)|<10^{-n}$, com sinal sempre do mesmo lado (por falta, se $x>0$).
- *Arredondamento* (escolhe o vizinho mais próximo): $|x-\mathrm{ar}_n(x)|\le \tfrac12\,10^{-n}$.

Logo, o limite de erro do arredondamento é metade do do truncamento, e em cada caso concreto $E_a^{\text{arred}}\le E_a^{\text{trunc}}$.

**Propagação de erros.** Se $y=f(x)$ e $x$ tem erro $\Delta x$, então, em primeira ordem,

$$\Delta y\approx f'(x)\,\Delta x,\qquad \frac{\Delta y}{y}\approx \underbrace{\frac{x f'(x)}{f(x)}}_{\text{número de condição}}\frac{\Delta x}{x}.$$

**Lei de Hagen–Poiseuille.** Para escoamento laminar, viscoso e estacionário em um tubo circular de raio $r$ e comprimento $L$:

$$Q=\frac{\pi r^4\,\Delta p}{8\,\mu\,L}.$$

Como $Q\propto r^4$, o número de condição em relação ao raio é

$$\frac{d\ln Q}{d\ln r}=4\quad\Longrightarrow\quad \frac{\Delta Q}{Q}\approx 4\,\frac{\Delta r}{r}.$$

Já o resultado exato para uma perturbação relativa $\varepsilon=\Delta r/r$ é

$$\frac{Q(r+\Delta r)}{Q(r)}-1=(1+\varepsilon)^4-1=4\varepsilon+6\varepsilon^2+4\varepsilon^3+\varepsilon^4,$$

e a aproximação linear $4\varepsilon$ só é boa quando $\varepsilon\ll1$. Analogamente, $Q\propto 1/\mu$ (número de condição $-1$) e $Q\propto\Delta p$ (número de condição $1$).

**Cancelamento catastrófico.** Para $\varepsilon$ pequeno, calcular

$$\delta_1=\frac{Q(r+\Delta r)-Q(r)}{Q(r)}\quad\text{(subtração de números próximos)}$$

perde dígitos significativos, enquanto $\delta_2=(1+\varepsilon)^4-1$ (ainda melhor expandido como $4\varepsilon+6\varepsilon^2+\dots$) é mais estável. O efeito aparece em `float32` para razões $\Delta r/r$ bem maiores do que em `float64`, pois $\varepsilon_{\text{maq}}^{(32)}\gg\varepsilon_{\text{maq}}^{(64)}$.

## 1.2 Estrutura da atividade

| Parte | Conteúdo |
|-------|----------|
| **A** | Truncamento e arredondamento de $\pi$, $98{,}76543$ e $0{,}00498765$ para $n=0,\dots,4$ casas; tabelas e gráfico semilog de $E_a$ em função de $n$. |
| **B** | Dez medições de pressão sistólica (mmHg): média, amplitude e desvio-padrão após arredondar/truncar para inteiro e arredondar com 1 casa. |
| **C** | Vazão em tubo de $r=0{,}80$ mm, $L=0{,}20$ m, $\mu=3{,}5\times10^{-3}$ Pa·s, $\Delta p=1200$ Pa. Cenários de arredondamento/truncamento de cada variável e varredura de sensibilidade para $r\in[0{,}70;0{,}90]$ mm. |
| **D** | Nanocateter ($r=50$ nm, $L=10\ \mu$m, $\Delta p=5000$ Pa): (D.1) erro geométrico $\pm\Delta r$; (D.2) `float32` vs `float64` e comparação $\delta_1\times\delta_2$; (D.3) discussão física. |
| **E** | Quadro-síntese em um único PNG ($1600\times1000$ px). |
| **GIF** | Animação do canal com $r$ variando de 45 a 55 nm. |

## 1.3 Resultados e conclusões

- **Referências de vazão:** $Q_C\approx 2{,}757\times10^{-7}\ \text{m}^3/\text{s}$ (tubo) e $Q_D\approx 3{,}506\times10^{-19}\ \text{m}^3/\text{s}$ (nanocateter).
- **A:** o arredondamento nunca é pior que o truncamento em erro absoluto; ambos decaem aproximadamente como $10^{-n}$.
- **B:** representações inteiras preservam bem a **média**, mas apagam a **variabilidade fina** (valores distintos colapsam no mesmo inteiro, reduzindo amplitude e desvio-padrão).
- **C:** com os dados fornecidos, $r=0{,}80$ mm e $\Delta p=1200$ Pa já são exatos nas casas pedidas; o efeito vem de $\mu$. Arredondar $\mu=0{,}0035$ para $0{,}004$ muda $Q$ por um fator $3{,}5/4$ ($\approx-12{,}5\,\%$); truncar para $0{,}003$ muda por $3{,}5/3$ ($\approx+16{,}7\,\%$). A varredura em $r$ mostra o amplificador $r^4$.
- **D:** em escala nanométrica, a razão superfície/volume cresce como $1/r$; o modelo de Hagen–Poiseuille passa a ser apenas uma aproximação didática. **Precisão aritmética e validade do modelo físico são conceitos distintos.**

---

# 2. Estabilidade e overflow na difusão de quantidade de movimento (escoamento de Couette)

**Notebook:** `Atividade_2_calculo_numerico_Caio_Pietro.ipynb`

## 2.1 Modelo

Fluido entre duas placas separadas por $H$; a placa em $y=0$ move-se com velocidade $U$ e a de $y=H$ está parada. Sem gradiente de pressão, a velocidade $u(y,t)$ obedece à equação de difusão

$$\frac{\partial u}{\partial t}=\nu\,\frac{\partial^2 u}{\partial y^2},\qquad u(0,t)=U,\quad u(H,t)=0,\quad u(y,0)=0\ (0<y\le H).$$

O regime estacionário é o perfil linear

$$u_{\text{est}}(y)=U\left(1-\frac{y}{H}\right),$$

e o tempo característico de difusão é $t_d\sim H^2/\nu$.

**Princípio do máximo.** Sem fontes, $0\le u(y,t)\le U$ para todo $(y,t)$. Qualquer solução numérica que o viole é fisicamente incorreta.

## 2.2 Esquema explícito (FTCS)

Com $\Delta y=H/(N-1)$ e $r=\nu\,\Delta t/\Delta y^2$:

$$u_i^{n+1}=r\,u_{i-1}^n+(1-2r)\,u_i^n+r\,u_{i+1}^n .$$

**Condição de estabilidade (análise de von Neumann).** Substituindo $u_i^n=G^n e^{\mathrm{i}\theta i}$, o fator de amplificação é

$$G(\theta)=1-4r\sin^2\!\left(\frac{\theta}{2}\right),\qquad |G(\theta)|\le1\ \ \forall\theta\iff r\le\frac12 .$$

Equivalentemente,

$$\Delta t\le\Delta t_{\max}=\frac{\Delta y^2}{2\nu}.$$

Para $r\le 1/2$ os três coeficientes são não negativos e somam 1: $u_i^{n+1}$ é uma **média ponderada (combinação convexa)** dos vizinhos, o que reproduz discretamente o princípio do máximo. Para $r>1/2$, o coeficiente $1-2r$ torna-se negativo, o esquema deixa de suavizar e passa a **amplificar** oscilações de alta frequência (o pior modo, $\theta\approx\pi$, tem $G\approx1-4r$).

## 2.3 Resultados

Dados: $H=0{,}01$ m, $\nu=10^{-4}$ m²/s, $U=1$ m/s, 21 pontos ($\Delta y=5\times10^{-4}$ m, $\Delta t_{\max}=1{,}25\times10^{-3}$ s).

| Caso | $\Delta t$ (s) | $r$ | Previsão |
|------|---------------|-----|----------|
| A | $0{,}001$ | $0{,}4$ | estável |
| B | $0{,}002$ | $0{,}8$ | instável |

- **Instabilidade ≠ overflow.** No caso B, $|G_{\min}|\approx|1-4r|=2{,}2$: o erro cresce geometricamente. O overflow só ocorre quando $2{,}2^{\,n}$ ultrapassa o maior valor representável, ou seja, após aproximadamente $n\approx \ln(x_{\max})/\ln 2{,}2$ passos (ordem de $10^2$ para `float32` e $9\times10^2$ para `float64`). **Mudar o tipo numérico apenas adia a falha**; a solução já estava errada muito antes.
- **Refinamento de malha.** Como $\Delta t_{\max}\propto\Delta y^2$, passar de 21 para 41 pontos divide $\Delta y$ por 2 e $\Delta t_{\max}$ por 4 ($3{,}125\times10^{-4}$ s). O passo $\Delta t=10^{-3}$ s, antes estável, passa a ter $r=1{,}6>1/2$ e falha. Com $r=0{,}25$ a simulação volta a ser estável.
- **Regime estacionário.** Com $6$ s simulados ($\gg t_d=1$ s) no caso A, o perfil numérico converge para $U(1-y/H)$, e o erro $E_\infty$ passa a refletir apenas o erro de discretização.

**Conclusão.** A correção da instabilidade está em reduzir $\Delta t$ de forma a manter $r\le1/2$, e não em trocar de precisão numérica.

---

# 3. Sistemas lineares: eliminação de Gauss

**Notebook:** `atividade_5_sistemas_lineares.ipynb`

## 3.1 Teoria

Um sistema linear de $n$ equações e $n$ incógnitas é escrito $A\mathbf{x}=\mathbf{b}$, com $A\in\mathbb{R}^{n\times n}$.

**Classificação (Rouché–Capelli).** Seja $[A\mid\mathbf{b}]$ a matriz aumentada:

| Condição | Classificação |
|----------|---------------|
| $\operatorname{posto}(A)=\operatorname{posto}([A\mid\mathbf{b}])=n$ | Possível e determinado (solução única) |
| $\operatorname{posto}(A)=\operatorname{posto}([A\mid\mathbf{b}])<n$ | Possível e indeterminado (infinitas soluções) |
| $\operatorname{posto}(A)<\operatorname{posto}([A\mid\mathbf{b}])$ | Impossível (sem solução) |

**Eliminação de Gauss.** Em $n-1$ etapas, zeram-se os elementos abaixo de cada pivô $a_{kk}^{(k-1)}$ por meio de

$$m_{ik}=\frac{a_{ik}^{(k-1)}}{a_{kk}^{(k-1)}},\qquad L_i\leftarrow L_i-m_{ik}L_k,\quad i>k,$$

obtendo um sistema triangular superior $U\mathbf{x}=\mathbf{c}$, resolvido por **substituição regressiva**:

$$x_i=\frac{1}{u_{ii}}\Bigl(c_i-\sum_{j=i+1}^{n}u_{ij}x_j\Bigr),\qquad i=n,\dots,1.$$

O custo é $\mathcal{O}\!\left(\tfrac23 n^3\right)$ operações. Sem pivoteamento, o método falha se algum pivô for nulo e perde precisão se algum for pequeno; por isso a prática padrão é o **pivoteamento parcial** (é o que `numpy.linalg.solve` faz via fatoração LU/LAPACK). Uma matriz estritamente diagonalmente dominante dispensa pivoteamento.

## 3.2 Conteúdo e resultados

1. **Forma matricial** de sistemas $2\times2$ e $3\times3$.
2. **Eliminação manual** de
   $$\begin{cases}2x+y-z=8\\-3x-y+2z=-11\\-2x+y+2z=-3\end{cases}\ \Longrightarrow\ (x,y,z)=(2,\,3,\,-1),$$
   com multiplicadores $m_{21}=-\tfrac32$, $m_{31}=-1$, $m_{32}=4$.
3. **Classificação** de três sistemas $2\times2$: $x+y=3$ com $2x+2y=6$ (infinitas soluções), com $2x+2y=7$ (impossível) e com $2x-y=0$ (solução única $(1,2)$).
4. **Implementação** `eliminacao_gauss(A, b)` sem pivoteamento, validada contra `numpy.linalg.solve` (diferença $\lesssim10^{-15}$).
5. **Aplicação — balanço térmico:**
   $$\begin{bmatrix}4&-1&0\\-1&4&-1\\0&-1&3\end{bmatrix}\begin{bmatrix}T_1\\T_2\\T_3\end{bmatrix}=\begin{bmatrix}15\\10\\10\end{bmatrix}\ \Longrightarrow\ T_1=T_2=T_3=5.$$
   A matriz é tridiagonal, simétrica e estritamente diagonalmente dominante; por isso a eliminação sem pivoteamento é segura. Fisicamente, o equilíbrio isotérmico indica ausência de fluxo líquido por condução entre nós adjacentes.

---

# 4. Método iterativo de Gauss–Seidel

**Notebook:** `Atividade_6_gauss_seidel.ipynb`

## 4.1 Teoria

Decompondo $A=L+D+U$ (parte estritamente inferior, diagonal e parte estritamente superior), o método de Gauss–Seidel resolve

$$(D+L)\,\mathbf{x}^{(k)}=\mathbf{b}-U\,\mathbf{x}^{(k-1)}\ \Longleftrightarrow\ \mathbf{x}^{(k)}=G\,\mathbf{x}^{(k-1)}+\mathbf{g},\qquad G=-(D+L)^{-1}U.$$

Componente a componente, usando **imediatamente** os valores já atualizados na mesma iteração:

$$x_i^{(k)}=\frac{1}{a_{ii}}\Bigl(b_i-\sum_{j<i}a_{ij}x_j^{(k)}-\sum_{j>i}a_{ij}x_j^{(k-1)}\Bigr).$$

**Teorema (convergência).** O método converge para a solução de $A\mathbf{x}=\mathbf{b}$ para qualquer $\mathbf{x}^{(0)}$ se e somente se $\rho(G)<1$. São condições **suficientes**:

- $A$ estritamente diagonalmente dominante por linhas: $|a_{ii}|>\sum_{j\ne i}|a_{ij}|$;
- critério de Sassenfeld: $\beta_i=\dfrac{1}{|a_{ii}|}\Bigl(\sum_{j<i}|a_{ij}|\beta_j+\sum_{j>i}|a_{ij}|\Bigr)$ com $\max_i\beta_i<1$;
- $A$ simétrica e definida positiva.

**Estimativa de erro.** Se $\|G\|<1$, então

$$\|\mathbf{x}^{(k)}-\mathbf{x}^*\|\le\frac{\|G\|}{1-\|G\|}\,\|\mathbf{x}^{(k)}-\mathbf{x}^{(k-1)}\|,$$

justificando o critério de parada $\|\mathbf{x}^{(k)}-\mathbf{x}^{(k-1)}\|_\infty<\text{tol}$. A convergência é **linear**: $\|\mathbf{e}^{(k)}\|\approx C\,\rho(G)^k$.

## 4.2 Problema e resultados

$$\begin{cases}10x-y+2z=6\\-x+11y-z=22\\2x-y+10z=-10\end{cases}\qquad A=\begin{bmatrix}10&-1&2\\-1&11&-1\\2&-1&10\end{bmatrix}.$$

- **Dominância diagonal:** $10>3$, $11>2$, $10>3$ — satisfeita; a convergência está garantida.
- **Iterações** ($\mathbf{x}^{(0)}=\mathbf{0}$), feitas manualmente:

| $k$ | $x^{(k)}$ | $y^{(k)}$ | $z^{(k)}$ | $\|\mathbf{x}^{(k)}-\mathbf{x}^{(k-1)}\|_\infty$ |
|----|-----------|-----------|-----------|------------------|
| 1 | 0,600000 | 2,054545 | −0,914545 | 2,054545 |
| 2 | 0,988364 | 2,006711 | −0,997002 | 0,388364 |
| 3 | 1,000071 | 2,000279 | −0,999986 | 0,011708 |

- **Implementação:** com tolerância $10^{-5}$, o método para em **6 iterações**, com solução $\approx(1{,}00000003;\ 1{,}99999998;\ -1{,}00000001)$ e erro real $\approx2{,}7\times10^{-8}$ em relação à solução exata $(1,\,2,\,-1)$.
- **Gráficos:** (a) $x^{(k)},y^{(k)},z^{(k)}$ convergindo às retas da solução exata; (b) erro entre iterações em escala semilog, aproximadamente retilíneo — assinatura de convergência linear.

---

# 5. Interpolação polinomial

**Notebook:** `Atividade_Interpolacao_Polinomial_Resolvida.ipynb`

## 5.1 Teoria

**Problema.** Dados $m=n+1$ nós distintos $x_0,\dots,x_n$ e valores $y_i$, encontrar $P$ com $P(x_i)=y_i$.

**Teorema (existência e unicidade).** Existe um único polinômio $P_n$ de grau $\le n$ tal que $P_n(x_i)=y_i$. A prova decorre de o sistema de Vandermonde ter determinante $\prod_{i<j}(x_j-x_i)\ne0$.

**Forma de Lagrange.**

$$P_n(x)=\sum_{i=0}^{n}y_i\,\ell_i(x),\qquad \ell_i(x)=\prod_{\substack{j=0\\j\ne i}}^{n}\frac{x-x_j}{x_i-x_j},\qquad \ell_i(x_j)=\delta_{ij}.$$

**Erro de interpolação.** Se $f\in C^{n+1}[a,b]$ e $y_i=f(x_i)$, para cada $x\in[a,b]$ existe $\xi\in(a,b)$ com

$$f(x)-P_n(x)=\frac{f^{(n+1)}(\xi)}{(n+1)!}\prod_{i=0}^{n}(x-x_i).$$

O fator $\prod(x-x_i)$ depende só dos nós, e é nele que atua a escolha da malha.

**Interpolação vs. extrapolação.** Interpolar é estimar em $[\min x_i,\max x_i]$; extrapolar, fora dele. Nesse segundo caso, $\prod(x-x_i)$ cresce rapidamente e o polinômio perde qualquer garantia.

**Fenômeno de Runge.** Para $f(t)=\dfrac{1}{1+25t^2}$ em $[-1,1]$ com nós equiespaçados, $\max|f-P_n|\to\infty$ quando $n\to\infty$ (a singularidade complexa em $\pm\mathrm{i}/5$ limita a convergência). Mais nós **não** significam melhor aproximação.

## 5.2 Resultados

- **Dados** $(-2,9),(-1,4),(0,1),(1,0)$: o polinômio de grau $\le3$ é
  $$P(x)=x^2-2x+1=(x-1)^2,$$
  de **grau 2**; o coeficiente de $x^3$ ($\sim10^{-16}$) é zero numérico. NumPy, SymPy (exato), `polyfit` e `scipy.interpolate.lagrange` concordam. Em $x=2$ (extrapolação), $P(2)=1$ — comportamento não sustentado por dado algum.
- **Dados de medição** $(0;1{,}2),(1;2{,}0),(2;2{,}7),(3;4{,}1)$: $P_B(x)=1{,}2+1{,}1167x-0{,}45x^2+0{,}1333x^3$ e $P_B(1{,}5)\approx2{,}3125$.
- **Sensibilidade a um dado.** Aumentar $y(2)$ em $0{,}5$ altera o polinômio por $0{,}5\,\ell_2(x)=-0{,}25\,x(x-1)(x-3)$, **não nula em todo ponto exceto os nós**: a perturbação é global, e $P_B(1{,}5)$ passa de $2{,}3125$ para $2{,}59375$.
- **Runge:** erro máximo em $[-1,1]$ de $\approx0{,}44$ ($5$ nós), $\approx1{,}05$ ($9$ nós) e $\approx7{,}2$ ($15$ nós).
- **Interpolação vs. regressão:** passar por todos os pontos é consequência da construção e **não** prova que as medições sejam exatas; com ruído, a regressão (grau baixo) ou splines costumam ser mais apropriadas.

---

# 6. Erros em interpolação: reconstrução da temperatura em uma barra aquecida

**Notebook:** `Atividade_Interpolacao_Erros.ipynb`

## 6.1 Problema físico

Barra homogênea de comprimento $L=6$ m, em regime estacionário, com condução 1D e geração interna de calor:

$$k\,\frac{d^2T}{dx^2}+\dot q'''(x)=0,\qquad T(0)=18\ ^\circ\mathrm{C},\quad T(L)=20{,}4\ ^\circ\mathrm{C}.$$

O perfil de referência (com $\xi=x/L$) é

$$T(x)=18+2{,}4\,\xi+2{,}5\sin(\pi\xi),$$

que satisfaz a equação para $\dot q'''(x)=\dfrac{2{,}5\,k\pi^2}{L^2}\sin\!\left(\dfrac{\pi x}{L}\right)\ge0$. Sensores medem $T$ em posições discretas e o objetivo é **estimar $T$ entre os sensores** e quantificar o erro.

**Métricas** (em $m$ pontos de uma malha fina, $e_j=p(x_j)-T(x_j)$):

$$E_{\max}=\max_j|e_j|,\qquad \mathrm{MAE}=\frac1m\sum_j|e_j|,\qquad \mathrm{RMSE}=\sqrt{\frac1m\sum_j e_j^2}.$$

## 6.2 Métodos comparados

| Método | Regularidade | Ordem do erro (função suave, passo $h$) |
|--------|--------------|-----------------------------------------|
| Spline linear | $C^0$ | $\mathcal{O}(h^2)$, com $\lvert e\rvert\le\tfrac{h^2}{8}\max\lvert f''\rvert$ |
| Spline quadrática ($c_0=0$) | $C^1$ | $\mathcal{O}(h^2)$–$\mathcal{O}(h^3)$, afetada pela condição arbitrária |
| Spline cúbica natural ($S''=0$ nas bordas) | $C^2$ | $\mathcal{O}(h^4)$ no interior; degradada nas bordas se $T''\ne0$ |
| Lagrange global (forma baricêntrica) | $C^\infty$ | Depende dos nós; ver abaixo |

**Nós de Chebyshev–Lobatto** em $[a,b]$:

$$x_k=\frac{a+b}{2}+\frac{b-a}{2}\cos\!\left(\frac{k\pi}{N-1}\right),\qquad k=0,\dots,N-1.$$

Eles concentram pontos nas bordas e minimizam (quase otimamente) $\max|\prod(x-x_i)|$ no termo de erro.

**Constante de Lebesgue.** Seja $\Lambda_N=\max_x\sum_i|\ell_i(x)|$. Para perturbações $\delta y$ nos dados, $\|\delta P\|_\infty\le\Lambda_N\|\delta y\|_\infty$. Para nós equiespaçados $\Lambda_N$ cresce **exponencialmente** em $N$, enquanto para nós de Chebyshev cresce só como $\mathcal{O}(\log N)$. Isso explica a instabilidade do Lagrange equiespaçado com $N$ grande e com ruído.

## 6.3 Resultados

**Etapa 1 — dados exatos, 7 sensores equiespaçados.**

| Método | $E_{\max}$ (°C) | RMSE (°C) |
|--------|-----------------|-----------|
| Lagrange global | $8{,}5\times10^{-5}$ | $3{,}3\times10^{-5}$ |
| Spline cúbica natural | $5{,}1\times10^{-4}$ | $2{,}4\times10^{-4}$ |
| Spline quadrática | $2{,}4\times10^{-2}$ | $1{,}6\times10^{-2}$ |
| Spline linear | $8{,}2\times10^{-2}$ | $4{,}4\times10^{-2}$ |

O perfil é analítico (reta + seno), logo bem aproximado por polinômios de grau 6.

**Etapa 2 — Lagrange: equiespaçado vs. Chebyshev.**

| $N$ | $E_{\max}$ equi. | $E_{\max}$ Cheb. | Razão |
|-----|------------------|------------------|-------|
| 5 | $4{,}5\times10^{-3}$ | $2{,}3\times10^{-3}$ | 2 |
| 9 | $1{,}0\times10^{-6}$ | $2{,}2\times10^{-7}$ | ≈ 5 |
| 13 | $5{,}9\times10^{-11}$ | $3{,}6\times10^{-12}$ | ≈ 16 |
| 17 | $2{,}0\times10^{-12}$ | $1{,}4\times10^{-14}$ | ≈ 140 |

Runge não aparece aqui porque $T$ é inteira (analítica) e suas derivadas de alta ordem são "domadas" por $1/(n+1)!$; isso **não** vale para funções com singularidades próximas ao intervalo.

**Etapa 3 — $N$ de 4 a 40 (erro e custo).** Não há método único superior para todo $N$:

| $N$ | Lagrange equi. | Lagrange Cheb. | Spline cúbica |
|-----|----------------|----------------|---------------|
| 4 | $1{,}1\times10^{-1}$ | $1{,}4\times10^{-1}$ | $\mathbf{1{,}0\times10^{-2}}$ |
| 8 | $6{,}1\times10^{-5}$ | $\mathbf{3{,}4\times10^{-5}}$ | $2{,}8\times10^{-4}$ |
| 20 | $1{,}6\times10^{-11}$ | $\mathbf{1{,}4\times10^{-14}}$ | $4{,}9\times10^{-6}$ |
| 40 | $9{,}8\times10^{-6}$ | $\mathbf{1{,}8\times10^{-14}}$ | $2{,}7\times10^{-7}$ |

Lagrange equiespaçado **piora** para $N$ grande (instabilidade); Chebyshev converge geometricamente até o piso de arredondamento ($\sim10^{-14}$); a spline cúbica converge algebricamente ($\sim N^{-4}$) e é estável. Quanto ao custo: construção baricêntrica $\mathcal{O}(N^2)$ e avaliação $\mathcal{O}(N)$ por ponto; spline cúbica $\mathcal{O}(N)$ (sistema tridiagonal) e $\mathcal{O}(\log N)$ por avaliação. Para $N\le40$ tudo leva milissegundos, e a **estabilidade**, não o custo, é o fator decisivo.

**Etapa 4 — sensores ruidosos** (ruído gaussiano $\sigma=0{,}10$ °C, 300 realizações de Monte Carlo). RMSE médio (°C):

| $N$ | Lagrange equi. | Lagrange Cheb. | Spline cúbica |
|-----|----------------|----------------|---------------|
| 5 | 0,097 | 0,092 | 0,085 |
| 9 | 0,169 | 0,095 | 0,089 |
| 13 | 0,795 | 0,097 | 0,093 |
| 17 | 6,3 | 0,099 | 0,091 |
| 25 | 648 | 0,099 | 0,093 |

- Interpolar **reproduz o ruído** nos nós; Lagrange equiespaçado o **amplifica** de modo catastrófico, enquanto spline cúbica e Lagrange–Chebyshev ficam com RMSE $\approx\sigma$.
- Aumentar $N$ além do ponto em que o erro de truncamento fica abaixo de $\sigma$ não melhora nada; se $\sigma$ for relevante, preferir **suavização/mínimos quadrados** e medições repetidas (redução $\sigma/\sqrt{m}$).
- **Extrapolação** (nós em $[0;4{,}5]$ m, avaliação até 6 m): a spline cúbica natural errou até $1{,}18$ °C em $x=6$ m, contra $0{,}010$ °C dentro do intervalo medido, pois $S''=0$ na borda é fisicamente incorreto ($T''\ne0$).

## 6.4 Recomendação técnica (síntese)

1. **Poucos sensores exatos:** spline cúbica natural.
2. **Muitos sensores, dados exatos e perfil suave:** Lagrange com nós de Chebyshev, *se* as posições puderem ser escolhidas; com malha equiespaçada, evitar Lagrange global para $N$ grande e usar spline cúbica.
3. **Com ruído:** não confiar na interpolação como filtro; usar suavização.
4. **Extremidades:** incluir as temperaturas de contorno (Dirichlet) como nós; considerar condições *clamped*/*not-a-knot*; **nunca extrapolar** além dos sensores.
5. **Limitações:** em campo, $e(x)$ não é calculável; estimar o erro por validação cruzada (deixar um sensor de fora) ou comparando métodos. Os resultados valem para um perfil suave e analítico — fontes localizadas ou descontinuidades mudam o quadro.

---
