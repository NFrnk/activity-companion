// Post-processing check: save each issue (corrected or confirmed as is) and move to the next.
const forms = [...document.querySelectorAll("form.issue")];

function focusNext(after) {
  const next = forms.slice(forms.indexOf(after) + 1).find((f) => f.isConnected) ?? forms.find((f) => f.isConnected);
  next?.querySelector("input").focus();
  next?.scrollIntoView({ block: "center", behavior: "smooth" });
}

for (const form of forms) {
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const input = form.querySelector("input");
    const body =
      form.dataset.kind === "number"
        ? { number: input.value ? Number(input.value) : null }
        : { terms: { [form.dataset.row]: input.value } };
    const res = await fetch(`/scans/${form.dataset.scan}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!res.ok) {
      document.getElementById("status").textContent = `Fehler: ${res.status} ${await res.text()}`;
      return;
    }
    const { duplicates } = await res.json();
    if (form.dataset.kind === "number" && duplicates.length) {
      // Saved, but tell the owner which other scan has the same number.
      const warning = form.querySelector(".duplicate");
      warning.hidden = false;
      warning.textContent = `Gespeichert – auch auf Scan ${duplicates.join(", ")}.`;
    }
    focusNext(form);
    form.remove();
    const open = document.getElementById("open");
    open.textContent = Number(open.textContent) - 1;
  });
}

forms[0]?.querySelector("input").focus();
