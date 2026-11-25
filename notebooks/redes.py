"""
Redes recurrentes en PyTorch (igual que en la clase del tercer corte).
Están en un archivo aparte porque la app de Streamlit necesita las mismas clases
para cargar los pesos guardados.
"""
import torch


class RNN(torch.nn.Module):
    """RNN simple, many to one: lee la ventana y usa solo el último estado oculto."""
    def __init__(self, n_variables, oculto=32):
        super().__init__()
        self.rnn = torch.nn.RNN(input_size=n_variables, hidden_size=oculto, batch_first=True)
        self.fc = torch.nn.Linear(oculto, 1)

    def forward(self, x):            # x: (batch, horas, variables)
        salida, h = self.rnn(x)      # salida: (batch, horas, oculto)
        return self.fc(salida[:, -1]).squeeze(-1)   # último paso -> (batch,)


class LSTM(torch.nn.Module):
    """Igual que la RNN, cambiando una línea: nn.RNN -> nn.LSTM (compuertas contra el gradiente que desaparece)."""
    def __init__(self, n_variables, oculto=64):
        super().__init__()
        self.rnn = torch.nn.LSTM(input_size=n_variables, hidden_size=oculto, batch_first=True)
        self.fc = torch.nn.Linear(oculto, 1)

    def forward(self, x):
        salida, (h, c) = self.rnn(x)
        return self.fc(salida[:, -1]).squeeze(-1)


class GRU(torch.nn.Module):
    """GRU: otra celda con compuertas (vista en clase junto a la LSTM). Tiene 2 compuertas en vez de 3,
    así que es más liviana que la LSTM."""
    def __init__(self, n_variables, oculto=64):
        super().__init__()
        self.rnn = torch.nn.GRU(input_size=n_variables, hidden_size=oculto, batch_first=True)
        self.fc = torch.nn.Linear(oculto, 1)

    def forward(self, x):
        salida, h = self.rnn(x)
        return self.fc(salida[:, -1]).squeeze(-1)


# ---------------------------------------------------------------
# Entrenamiento con parada temprana (compartido por los notebooks)
# ---------------------------------------------------------------
import numpy as np
from torch.utils.data import TensorDataset, DataLoader


def cargador(X, y, mezclar, batch=512):
    return DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(y)), batch_size=batch, shuffle=mezclar)


def entrenar(modelo, X_tr, y_tr, X_va, y_va, epocas=50, lr=2e-3, paciencia=None, verbose=True, cada=5):
    """Adam + MSELoss durante `epocas` épocas (50 por defecto, todas completas).
    Al final se restauran los pesos de la época con menor error de validación
    (lo mismo que restore_best_weights en Keras). Si se da `paciencia`, además se usa parada temprana."""
    carga_tr, carga_va = cargador(X_tr, y_tr, True), cargador(X_va, y_va, False)
    optimizador = torch.optim.Adam(modelo.parameters(), lr=lr)
    criterio = torch.nn.MSELoss()
    historia = {"entrenamiento": [], "validacion": []}
    mejor, mejor_estado, sin_mejorar = np.inf, None, 0
    for epoca in range(1, epocas + 1):
        modelo.train(); perdidas = []
        for X, y in carga_tr:
            optimizador.zero_grad()
            perdida = criterio(modelo(X), y)
            perdida.backward()
            optimizador.step()
            perdidas.append(perdida.item())
        val = float(np.mean(evaluar_perdida(modelo, carga_va, criterio)))
        historia["entrenamiento"].append(float(np.mean(perdidas))); historia["validacion"].append(val)
        if verbose and (epoca % cada == 0 or epoca == 1):
            print(f"  época {epoca:2d}  entrenamiento {np.mean(perdidas):.4f}  validación {val:.4f}")
        if val < mejor:
            mejor, sin_mejorar, mejor_epoca = val, 0, epoca
            mejor_estado = {k: v.detach().clone() for k, v in modelo.state_dict().items()}
        else:
            sin_mejorar += 1
            if paciencia is not None and sin_mejorar >= paciencia:
                if verbose:
                    print("  parada temprana")
                break
    modelo.load_state_dict(mejor_estado)
    historia["mejor_validacion"] = mejor
    historia["mejor_epoca"] = mejor_epoca
    if verbose:
        print(f"  {len(historia['validacion'])} épocas entrenadas; se restauran los pesos de la época {mejor_epoca}")
    return historia


def evaluar_perdida(modelo, carga, criterio):
    modelo.eval()
    with torch.no_grad():
        return [criterio(modelo(X), y).item() for X, y in carga]


def predecir(modelo, X, batch=1024):
    modelo.eval()
    with torch.no_grad():
        return np.concatenate([modelo(torch.from_numpy(X[i:i + batch])).numpy() for i in range(0, len(X), batch)])


class RecurrenteMulti(torch.nn.Module):
    """Red recurrente que lee las últimas horas y entrega 24 valores (las próximas 24 horas).
    tipo: 'RNN', 'GRU' o 'LSTM'. capas: cuántas capas recurrentes apiladas."""
    CELDAS = {"RNN": torch.nn.RNN, "GRU": torch.nn.GRU, "LSTM": torch.nn.LSTM}

    def __init__(self, n_variables, tipo="LSTM", oculto=64, capas=1, salidas=24, dropout=0.0):
        super().__init__()
        self.rnn = self.CELDAS[tipo](input_size=n_variables, hidden_size=oculto, num_layers=capas,
                                     batch_first=True, dropout=dropout if capas > 1 else 0.0)
        self.fc = torch.nn.Linear(oculto, salidas)

    def forward(self, x):
        salida, _ = self.rnn(x)
        return self.fc(salida[:, -1])          # (batch, 24)
