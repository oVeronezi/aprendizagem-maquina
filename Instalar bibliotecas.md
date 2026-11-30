# Instalar as bibliotecas dos exercícios (MLP, Perceptron e K-means)

Bibliotecas importadas nos códigos das aulas 10, 11 e 12 e das provas P2:

| Biblioteca | Onde é usada |
|---|---|
| `numpy` | K-means, Perceptron e MLP |
| `matplotlib` | K-means, Perceptron e MLP (gráficos) |
| `torch` | MLP |

`time` e `csv` também aparecem nos códigos, mas já vêm com o Python e **não precisam ser instalados**.

## Comando

```bash
pip install numpy matplotlib torch
```

Se o `pip` não for reconhecido (comum no Windows), use:

```bash
python -m pip install numpy matplotlib torch
```

## Dentro do Jupyter / VS Code

Se o notebook disser `ModuleNotFoundError`, rode esta linha em uma célula e reinicie o kernel depois:

```python
%pip install numpy matplotlib torch
```

## Observação

Na saída do MLP, a mensagem `Cuda habilitado? False` é normal: sem placa NVIDIA o código roda na CPU.
