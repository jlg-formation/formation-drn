export default function PageExplication() {
  return (
    <section className="page page-explication">
      <h2>Comprendre le GAN</h2>
      <p>
        Un <strong>GAN</strong> (<em>Generative Adversarial Network</em>) oppose deux réseaux de neurones qui
        s'entraînent en même temps.
      </p>

      <h3>Le générateur</h3>
      <p>
        Il reçoit un <strong>bruit</strong> aléatoire (ici deux nombres tirés selon une loi normale) et le
        transforme en une image 28×28 de chiffre manuscrit. C'est lui qu'on utilise sur ce site : chaque bruit
        donne un chiffre différent, et des bruits proches donnent des chiffres proches.
      </p>

      <h3>Le discriminateur</h3>
      <p>
        Il reçoit une image, vraie (issue de MNIST) ou fausse (produite par le générateur), et doit dire si elle
        est authentique. Il n'est utile que pendant l'entraînement.
      </p>

      <h3>L'entraînement</h3>
      <ol>
        <li>Le discriminateur apprend à mieux distinguer vrais et faux chiffres.</li>
        <li>Le générateur apprend à produire des images que le discriminateur prend pour vraies.</li>
        <li>On répète ces deux étapes, époque après époque.</li>
      </ol>
      <p>
        Les deux réseaux se font progresser mutuellement. Le but est l'équilibre : le discriminateur hésite
        (proche de 50 % de bonnes réponses), et le générateur produit des chiffres réalistes.
      </p>

      <h3>Paramètres utilisés</h3>
      <ul>
        <li>Bruit de dimension 2 (deux nombres par image) : on peut ainsi visualiser tout l'espace latent.</li>
        <li>Optimiseur Adam, taux d'apprentissage 0,0002, lots de 128 images.</li>
        <li>Lissage des étiquettes : les vraies images sont notées 0,9 au lieu de 1, pour stabiliser l'entraînement.</li>
      </ul>
    </section>
  )
}
