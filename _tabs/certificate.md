---
icon: fas fa-certificate
order: 5
---

<link rel="icon" type="image/x-icon" href="{{ '/assets/img/favicons/ild01@4x.ico' | relative_url }}">



## Licenses & Certifications

<div class="certs">
{% for c in site.data.certificates %}
<article class="cert">
{% if c.logo %}<div class="cert-logo cert-img" style="background-image: url('{{ c.logo | relative_url }}')" aria-hidden="true"></div>{% else %}<div class="cert-logo" aria-hidden="true">{% if c.icon != "" %}<i class="{{ c.icon }}"></i>{% else %}{{ c.initials }}{% endif %}</div>{% endif %}
<div class="cert-body">
<div class="cert-title">{{ c.title }}</div>
<div class="cert-issuer">{{ c.issuer }}</div>
<div class="cert-meta">Issued {{ c.date }}</div>
{% if c.id != "" %}<div class="cert-meta">Credential ID {{ c.id }}</div>{% endif %}
{% if c.url != "" %}<a class="cert-link" href="{{ c.url }}" target="_blank" rel="noopener">Show credential <i class="fas fa-arrow-up-right-from-square"></i></a>{% endif %}
{% if c.skills.size > 0 %}<div class="cert-skills"><strong>Skills:</strong> {{ c.skills | join: " · " }}</div>{% endif %}
</div>
</article>
{% endfor %}
</div>

<style>
.certs { display: grid; grid-template-columns: repeat(auto-fill, minmax(19rem, 1fr)); gap: 1rem; margin-bottom: 2rem; }
.cert { display: flex; gap: .9rem; padding: 1rem; border: 1px solid var(--main-border-color); border-radius: .75rem; background: var(--card-bg); }
.cert-logo { flex: 0 0 3rem; height: 3rem; display: flex; align-items: center; justify-content: center; border-radius: .5rem;
  border: 1px solid var(--main-border-color); font-size: 1.5rem; font-weight: 700; }
.cert-logo:not(:has(i)) { font-size: .95rem; }
.cert-img { background: #fff center / contain no-repeat; }
.cert-body { display: flex; flex-direction: column; align-items: flex-start; min-width: 0; line-height: 1.45; }
.cert-title { font-weight: 700; color: var(--heading-color); }
.cert-meta { font-size: .85rem; color: var(--text-muted-color); }
.cert-issuer { font-size: .92rem; }
.content a.cert-link { margin-top: .6rem; padding: .2rem .9rem; border: 1px solid var(--link-color); border-radius: 2rem; font-size: .88rem; }
.cert-skills, .cert-text { margin-top: .6rem; font-size: .85rem; }
.cert-image { max-width: 100%; border-radius: .5rem; margin-top: .6rem; }
</style>

## Honors & Awards

<div class="certs">
{% for h in site.data.honors %}
<article class="cert">
{% if h.logo %}<div class="cert-logo cert-img" style="background-image: url('{{ h.logo | relative_url }}')" aria-hidden="true"></div>{% else %}<div class="cert-logo" aria-hidden="true"><i class="{{ h.icon }}"></i></div>{% endif %}
<div class="cert-body">
<div class="cert-title">{{ h.title }}</div>
<div class="cert-issuer">{% if h.url %}<a href="{{ h.url }}" target="_blank" rel="noopener">{{ h.issuer }}</a>{% else %}{{ h.issuer }}{% endif %}</div>
{% if h.date != "" %}<div class="cert-meta">{{ h.date }}</div>{% endif %}
<div class="cert-text">{{ h.text }}</div>
{% if h.image != "" %}<img class="cert-image" src="{{ h.image | relative_url }}" alt="{{ h.title }}">{% endif %}
</div>
</article>
{% endfor %}
</div>
