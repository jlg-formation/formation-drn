import { CLASSES, COULEURS } from './segmentation'

function PageExplication() {
  return (
    <main className="page">
      <header className="topbar">
        <a className="brand" href="/">
          <span className="brand-mark">px</span>
          <span>Atelier<span className="brand-light"> segmentation</span></span>
        </a>
        <nav className="nav" aria-label="Pages">
          <a href="/" aria-current="page">Explication</a>
          <a href="/app">Application</a>
        </nav>
      </header>

      <section className="explication">
        <h1>Classer chaque pixel</h1>
        <p>
          La segmentation sémantique attribue une classe à chaque pixel d'une image. Ici, la classe
          est le chiffre (0 à 9) ou le fond. Le réseau sort donc un masque de la même taille que l'image.
        </p>

        <h2>Le jeu de données</h2>
        <p>
          Les scènes sont synthétiques : on colle 1 à 3 chiffres MNIST sur un fond noir de 64 × 64 pixels.
          Le masque réel est connu exactement, car on sait où chaque chiffre a été collé.
        </p>

        <h2>Le réseau</h2>
        <p>
          Un CNN sans réduction de résolution : 5 convolutions 3 × 3 <strong>dilatées</strong> (dilatations 1, 2, 4, 8, 16)
          suivies d'une convolution 1 × 1 qui produit 11 scores par pixel. Le champ de vision atteint environ 63 × 63 pixels.
        </p>

        <h2>Entrée et sortie</h2>
        <ul>
          <li>
            <strong>Entrée</strong> : une image en niveaux de gris, tenseur <code>(N, 1, 64, 64)</code> en float32,
            valeurs entre 0 (noir) et 1 (blanc). N est le nombre d'images du lot ; dans le navigateur, N = 1.
          </li>
          <li>
            <strong>Sortie</strong> : 11 scores par pixel (logits), tenseur <code>(N, 11, 64, 64)</code>. Le canal 0 correspond
            au fond, les canaux 1 à 10 aux chiffres 0 à 9. Le masque prédit, de taille <code>(64, 64)</code>, prend pour
            chaque pixel l'indice du score maximum (argmax) sur les 11 canaux.
          </li>
        </ul>

        <h2>Les classes</h2>
        <div className="legende" aria-label="Légende des classes">
          {CLASSES.map((nom, classe) => (
            <span key={nom} className="legende-item">
              <span className="pastille" style={{ background: COULEURS[classe] }} />{nom}
            </span>
          ))}
        </div>

        <h2>Mesurer</h2>
        <p>
          <strong>Pixel accuracy</strong> : part des pixels bien classés. Le fond est majoritaire, donc ce score peut être trompeur.
          <strong> IoU</strong> (intersection sur union) par classe : aire commune entre la prédiction et la vérité, divisée
          par l'aire couverte par l'une ou l'autre. Le <strong>mIoU</strong> est la moyenne de ces IoU.
        </p>

        <div className="discussion">
          <h2>À discuter</h2>
          <ol>
            <li><strong>Pourquoi pas de couche dense ?</strong> Le réseau ne réduit pas la grille : il sort 11 scores par pixel, donc un masque de la même taille que l'image.</li>
            <li><strong>Quel champ de vision ?</strong> Les convolutions dilatées (1, 2, 4, 8, 16) voient environ 63 × 63 pixels. Que se passe-t-il pour un chiffre plus grand que cela ?</li>
            <li><strong>La pixel accuracy suffit-elle ?</strong> Le fond occupe la plupart des pixels : un réseau qui ne prédit que le fond aurait déjà une bonne pixel accuracy. Comparez-la au mIoU.</li>
            <li><strong>Que se passe-t-il avec un fond bruité ?</strong> Le modèle a été entraîné sur fond noir : ajoutez du bruit dans le générateur de données et observez les erreurs.</li>
            <li><strong>Où le réseau se trompe-t-il ?</strong> Regardez les bords des chiffres et les zones où deux chiffres se superposent.</li>
          </ol>
        </div>

        <a className="generate-button" href="/app">Ouvrir l'application</a>
      </section>
    </main>
  )
}

export default PageExplication
