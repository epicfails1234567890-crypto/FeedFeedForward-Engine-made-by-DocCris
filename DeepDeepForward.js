const sigmoide = x => 1 / (1 + Math.exp(-x));
const dSigmoide = y => y * (1 - y);

class Capa {
    constructor(nEntradas, nNeuronas) {
        this.neuronas = Array.from({ length: nNeuronas }, () => ({
            pesos: Array.from({ length: nEntradas }, () => Math.random() * 2 - 1),
            bias: Math.random() * 2 - 1,
            gradiente: 0,
            salida: 0
        }));
    }

    procesar(inputs) {
        return this.neuronas.map(n => {
            let suma = n.bias;
            for (let i = 0; i < n.pesos.length; i++) suma += n.pesos[i] * inputs[i];
            n.salida = sigmoide(suma);
            return n.salida;
        });
    }
}

class RedDeep {
    constructor(nIn, arrayOcultas, nOut) {
        this.capas = [];
        let entradasActuales = nIn;
        [...arrayOcultas, nOut].forEach(tamano => {
            this.capas.push(new Capa(entradasActuales, tamano));
            entradasActuales = tamano;
        });
        this.tasa = 0.3; 
    }

    forward(inputs) {
        let actual = inputs;
        this.capas.forEach(capa => { actual = capa.procesar(actual); });
        return actual;
    }

    entrenar(inputs, objetivos) {
        // 1. Forward Pass (guardando activaciones)
        let activaciones = [inputs];
        this.capas.forEach(capa => {
            activaciones.push(capa.procesar(activaciones[activaciones.length - 1]));
        });

        // 2. Backpropagation (Cálculo de gradientes)
        for (let i = this.capas.length - 1; i >= 0; i--) {
            const capaActual = this.capas[i];
            const salidasCapa = activaciones[i + 1];

            if (i === this.capas.length - 1) { // Capa Salida
                capaActual.neuronas.forEach((n, j) => {
                    n.gradiente = (objetivos[j] - salidasCapa[j]) * dSigmoide(salidasCapa[j]);
                });
            } else { // Capas Ocultas
                const capaSig = this.capas[i + 1];
                capaActual.neuronas.forEach((n, j) => {
                    let sumaError = 0;
                    capaSig.neuronas.forEach(nS => { sumaError += nS.gradiente * nS.pesos[j]; });
                    n.gradiente = sumaError * dSigmoide(salidasCapa[j]);
                });
            }
        }

        // 3. Update Pesos
        this.capas.forEach((capa, i) => {
            const entradasPrevias = activaciones[i];
            capa.neuronas.forEach(n => {
                for (let j = 0; j < n.pesos.length; j++) {
                    n.pesos[j] += this.tasa * n.gradiente * entradasPrevias[j];
                }
                n.bias += this.tasa * n.gradiente;
            });
        });
    }
}

let brain;
function reiniciar() {
    const inputStr = document.getElementById('capas-input').value;
    const arrayOcultas = inputStr.split(',').map(v => parseInt(v.trim())).filter(v => !isNaN(v));
    brain = new RedDeep(3, arrayOcultas, 3);
    
    const tbody = document.getElementById('tabla');
    tbody.innerHTML = "";
    for (let i = 0; i < 8; i++) {
        const a=(i>>2)&1, b=(i>>1)&1, c=i&1;
        tbody.innerHTML += `<tr>
            <td>[${a},${b},${c}]</td>
            <td><input id="obj_${i}" class="target-box" value="${i===0||i===7?'1,0,1':'0,0,0'}"></td>
            <td id="raw_${i}" style="font-family:monospace; font-size:0.75rem"></td>
            <td id="bin_${i}"></td>
        </tr>`;
    }
}