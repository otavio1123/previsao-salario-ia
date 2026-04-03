async function treinarEPrever() {

    const textoStatus = document.getElementById("status");
    const textoResultado = document.getElementById("resultado");

    const anosDigitados = Number(document.getElementById("anosExperiencia").value);

    textoStatus.innerText = "Status: Treinando a IA...";

    const modelo = tf.sequential();
    modelo.add(tf.layers.dense({
        units: 1,
        inputShape: [1]
    }));

    modelo.compile({
        loss: 'meanSquaredError',
        optimizer: 'sgd'
    });

    // X = anos de experiência
    // Y = salário estimado
    const dadosEntrada = tf.tensor2d([1, 2, 3, 4, 5], [5, 1]);
    const dadosSaida = tf.tensor2d([2000, 3000, 4000, 5000, 6000], [5, 1]);

    await modelo.fit(dadosEntrada, dadosSaida, {
        epochs: 200
    });

    textoStatus.innerText = "Status: IA treinada!";

    const previsao = modelo.predict(
        tf.tensor2d([anosDigitados], [1, 1])
    );

    const valorPrevisto = previsao.dataSync()[0];

    textoResultado.innerText =
        "Salário previsto: R$ " + valorPrevisto.toFixed(2);
}