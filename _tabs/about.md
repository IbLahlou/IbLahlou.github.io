---
# the default layout is 'page'
icon: fas fa-info-circle
order: 4
audio: /assets/audio/about.mp3
listen_title: "Hear my story"
listen_summary: "Under two minutes"
listen_note: "Spoken by an AI copy of my voice."
---

<link rel="icon" type="image/x-icon" href="{{ '/assets/img/favicons/ild01@4x.ico' | relative_url }}">

<p class="ab-lead">I'm <strong>Ibrahim Lahlou</strong>, a data scientist and machine learning operations (MLOps) engineer in Casablanca. I like to understand a thing before I trust it, and to build it so that it lasts.</p>

<p>My work starts where the notebook ends: serving a model, watching the data it sees, and noticing when yesterday's right answer has become wrong.</p>

<div class="ab-actions">
<a class="ab-main" href="https://www.linkedin.com/in/ibrahim-lahlou-ild01" target="_blank" rel="noopener"><i class="fab fa-linkedin"></i> Connect on LinkedIn</a>
<a href="{{ '/projects/' | relative_url }}">See my projects</a>
<a href="{{ '/certificate/' | relative_url }}">Certifications</a>
</div>

{% include listen.html %}

## How I work

<div class="ab-three">
<div><strong>Understand first</strong><span>An idea is a hypothesis, and a hypothesis has to survive a test.</span></div>
<div><strong>Draw it</strong><span>When I can turn an idea into a picture, I know I have it.</span></div>
<div><strong>Write it down</strong><span>What I want to keep goes on this blog.</span></div>
</div>

## Experience

<ol class="ab-time">
<li>
<i class="ab-logo ab-co" style="background-image:url({{ '/assets/img/logos/dice.webp' | relative_url }})" aria-hidden="true"></i>
<span class="ab-when">Oct 2024 to today</span>
<strong>Junior Data Scientist Engineer</strong>
<span class="ab-where">DICE | DATALAB, Mohammed VI Polytechnic University (UM6P)</span>
<p>I take care of how speech services start, talk to each other and get tested: services that listen to someone read, in French or in Arabic, and tell them how well they said it.</p>
</li>
<li>
<i class="ab-logo ab-co" style="background-image:url({{ '/assets/img/logos/dice.webp' | relative_url }})" aria-hidden="true"></i>
<span class="ab-when">Feb to Oct 2024</span>
<strong>MLOps Engineering Intern</strong>
<span class="ab-where">DICE | DATALAB, UM6P</span>
<p>I built and deployed a model serving app for forensic image matching, wrote templates for serving and retraining, and tracked drift with the Kolmogorov-Smirnov test.</p>
</li>
<li>
<i class="ab-logo ab-co" style="background-image:url({{ '/assets/img/logos/3d-smart-factory.webp' | relative_url }})" aria-hidden="true"></i>
<span class="ab-when">Jun to Aug 2023</span>
<strong>MLOps Engineering Intern</strong>
<span class="ab-where">3D Smart Factory</span>
<p>I built a text processing and retraining pipeline on AWS S3, and served it with Flask, packaged in containers for Amazon Web Services (AWS).</p>
</li>
<li>
<i class="ab-logo ab-co" style="background-image:url({{ '/assets/img/logos/wikreate.webp' | relative_url }})" aria-hidden="true"></i>
<span class="ab-when">Aug to Sep 2022</span>
<strong>Web Development Intern</strong>
<span class="ab-where">Wikreate Agency</span>
<p>I built a data interface with React and a REST API with Laravel.</p>
</li>
</ol>

## Hackathons

<div class="ab-hacks">
<a href="{{ '/projects/' | relative_url }}"><i class="ab-logo" style="background-image:url({{ '/assets/img/logos/ai-crafters.webp' | relative_url }})" aria-hidden="true"></i><span><strong>First prize, voice agent</strong>AI Crafters, Casablanca, 2025</span></a>
<a href="{{ '/projects/' | relative_url }}"><i class="ab-logo" style="background-image:url({{ '/assets/img/logos/sdaia.webp' | relative_url }})" aria-hidden="true"></i><span><strong>Finalist, Allam Challenge</strong>Arabic language model, Riyadh, 2024</span></a>
</div>

## About the blog

These posts are notes more than tutorials. I write them to think out loud and to situate ideas next to each other — what drift actually means versus selection bias, where temperature scaling sits relative to other calibration methods, how convolution and attention compare on a few specific points. The aim is to map the terrain in my own head and have somewhere to point when I need to come back to it.

Read each post as a sketch with a bit of depth in specific places, not as a textbook. If something looks wrong or under-argued, it probably is.

## Contact

<div class="ab-contact">
<a href="https://github.com/IbLahlou" target="_blank" rel="noopener"><i class="fab fa-github" aria-hidden="true"></i><span><strong>GitHub</strong>@IbLahlou</span></a>
<a href="https://www.linkedin.com/in/ibrahim-lahlou-ild01" target="_blank" rel="noopener"><i class="fab fa-linkedin" aria-hidden="true"></i><span><strong>LinkedIn</strong>ibrahim-lahlou-ild01</span></a>
<a href="https://www.kaggle.com/ibrahimld01" target="_blank" rel="noopener"><i class="fab fa-kaggle" aria-hidden="true"></i><span><strong>Kaggle</strong>ibrahimld01</span></a>
<a href="https://twitter.com/ILoDo01" target="_blank" rel="noopener"><i class="fab fa-x-twitter" aria-hidden="true"></i><span><strong>Twitter/X</strong>@ILoDo01</span></a>
<a href="mailto:ibrahimlahlou021@gmail.com"><i class="fas fa-envelope" aria-hidden="true"></i><span><strong>Email</strong>ibrahimlahlou021@gmail.com</span></a>
</div>

<style>
.content p.ab-lead { font-size: 1.15rem; line-height: 1.8; }
.ab-actions { display: flex; flex-wrap: wrap; gap: .6rem; margin: 1rem 0 2rem; }
.content .ab-actions a { padding: .35rem 1.1rem; border: 1px solid var(--link-color); border-radius: 2rem; font-size: .92rem; }
.content .ab-actions a.ab-main { background: var(--link-color); color: var(--main-bg); font-weight: 600; }
.ab-time { list-style: none; padding-left: .5rem !important; margin: 1.2rem 0 2rem; }
.content .ab-time li { position: relative; margin: 0; padding: 0 0 1.6rem 1.6rem; border-left: 2px solid var(--main-border-color); }
.content .ab-time li:last-child { border-left-color: transparent; padding-bottom: 0; }
.ab-time li::before { content: ""; position: absolute; left: -7px; top: .45rem; width: 12px; height: 12px; border-radius: 50%; background: var(--main-bg); border: 2px solid var(--link-color); }
.content .ab-time li:first-child::before { background: var(--link-color); }
.ab-time strong { display: block; color: var(--heading-color); }
.ab-when, .ab-where { display: block; font-size: .85rem; color: var(--text-muted-color); }
.content .ab-time p { margin: .35rem 0 0; }
.ab-three { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1.25rem; margin: 1rem 0 2rem; }
.ab-three div { border-top: 2px solid var(--link-color); padding-top: .7rem; }
.ab-three strong, .ab-hacks strong, .ab-contact strong { display: block; color: var(--heading-color); }
.ab-hacks, .ab-contact { display: grid; grid-template-columns: repeat(auto-fit, minmax(15rem, 1fr)); gap: .8rem; margin: 1rem 0 2rem; }
.content .ab-hacks a, .content .ab-contact a { display: flex; align-items: center; gap: .8rem; padding: .7rem .9rem; border: 1px solid var(--main-border-color); border-radius: .6rem; color: var(--text-color); font-size: .9rem; line-height: 1.5; min-width: 0; overflow-wrap: anywhere; }
.content .ab-hacks a:hover, .content .ab-contact a:hover { border-color: var(--link-color); }
.ab-logo { flex: none; width: 44px; height: 44px; border-radius: .4rem; background: #fff center / contain no-repeat; }
.ab-contact i { width: 1.4rem; text-align: center; font-size: 1.2rem; color: var(--link-color); }
@media (max-width: 576px) { .ab-three { grid-template-columns: 1fr; } }
.content .ab-time li { padding-right: 56px; }
.ab-co { position: absolute; top: .2rem; right: 0; border: 1px solid var(--main-border-color); }
</style>
