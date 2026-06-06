class I {
    constructor(entradasIniciales) {
        this.capas = []
        // Guardamos las entradas del dataset. Todavía no hay ninguna capa creada.
        this.ultimaCantidadNeuronas = entradasIniciales
    }

    // Cada vez que usas $(), creas una capa nueva usando como entradas 
    // el tamaño de la capa anterior (o las entradas iniciales si es la primera)
    N(neuronas) {
        this.capas.push(new Layer(this.ultimaCantidadNeuronas, neuronas))
        // Actualizamos el contador para la siguiente capa
        this.ultimaCantidadNeuronas = neuronas
        return this // Permite encadenar con otro .$(x)
    }

    front(inputs) {
        let activ = inputs
        for (let capa of this.capas) {
            activ = capa.forward(activ)
        }
        return activ
    }

    back(inputs, targets, lr = 0.1) {
        // 1. Forward propagation (guardando las activaciones de cada capa)
        let activaciones = [inputs]
        for (let capa of this.capas) {
            activaciones.push(capa.forward(activaciones[activaciones.length - 1]))
        }

        // 2. Calcular Deltas (Error * Derivada) desde la última capa hacia atrás
        let deltas = []
        let capasDerivadas = this.capas.map(capa => capa.salidas.map(y => capa.dSigmoid(y)))

        // Delta de la capa de salida
        let salida = activaciones[activaciones.length - 1]
        let deltaSalida = salida.map((o, i) => (targets[i] - o) * capasDerivadas[capasDerivadas.length - 1][i])
        deltas.push(deltaSalida)

        // Deltas de las capas ocultas (Backpropagation)
        for (let i = this.capas.length - 1; i > 0; i--) {
            let capaActual = this.capas[i]
            let deltaPrevio = []

            for (let j = 0; j < this.capas[i - 1].neuronas.length; j++) {
                let error = 0
                for (let k = 0; k < capaActual.neuronas.length; k++) {
                    error += deltas[deltas.length - 1][k] * capaActual.neuronas[k].pesos[j]
                }
                deltaPrevio.push(error * capasDerivadas[i - 1][j])
            }
            deltas.push(deltaPrevio)
        }
        deltas.reverse()

        // 3. Modificar pesos y biases
        for (let i = 0; i < this.capas.length; i++) {
            this.capas[i].update(activaciones[i], deltas[i], lr)
        }
    }
}

class Layer {
    constructor(entradas, neuronas) {
        this.neuronas = []
        this.salidas = []

        for (let n = 0; n < neuronas; n++) {
            this.neuronas.push({
                bias: Math.random() * 2 - 1,
                pesos: Array.from({ length: entradas }, () => Math.random() * 2 - 1)
            })
        }
    }

    sigmoid(x) { return 1 / (1 + Math.exp(-x)) }
    dSigmoid(y) { return y * (1 - y) }

    forward(inputs) {
        this.salidas = this.neuronas.map(neurona => {
            let suma = neurona.pesos.reduce((s, w, i) => s + w * inputs[i], neurona.bias)
            return this.sigmoid(suma)
        })
        return this.salidas
    }

    update(inputs, deltas, lr) {
        for (let n = 0; n < this.neuronas.length; n++) {
            let neurona = this.neuronas[n]
            let delta = deltas[n]

            for (let i = 0; i < neurona.pesos.length; i++) {
                neurona.pesos[i] += lr * delta * inputs[i]
            }
            neurona.bias += lr * delta
        }
    }
}