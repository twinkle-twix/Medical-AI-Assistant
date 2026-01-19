// =======================
// UI HELPERS
// =======================
function addUserMessage(text) {
    const box = document.getElementById("chat-box");
    box.innerHTML += `
        <div class="user-msg">
            ${text}
        </div>
    `;
    box.scrollTop = box.scrollHeight;
}

function addBotMessage(text) {
    const box = document.getElementById("chat-box");
    box.innerHTML += `
        <div class="bot-msg">
            <img src="${window.botAvatarUrl}" class="avatar-small">
            <div>${text}</div>
        </div>
    `;
    box.scrollTop = box.scrollHeight;
}

function showTyping() {
    document.getElementById("typing-indicator").classList.remove("d-none");
}
function hideTyping() {
    document.getElementById("typing-indicator").classList.add("d-none");
}

// Track follow-up state
window.expectFollowup = false;

// =======================
// MAIN SEND FUNCTION
// =======================
async function sendMessage() {
    const input = document.getElementById("user-input");
    const text = input.value.trim();

    if (!text) return;

    addUserMessage(text);

    let endpoint = "/chat";
    let payload = { message: text };

    if (window.expectFollowup) {
        endpoint = "/followup";
        payload = { answer: text };
    }

    input.value = "";

    showTyping();

    try {
        const res = await fetch(endpoint, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload)
        });

        const data = await res.json();

        hideTyping();
        addBotMessage(data.reply);

        window.expectFollowup = data.followup === true;

    } catch (e) {
        hideTyping();
        addBotMessage("⚠️ Error communicating with server.");
    }
}

// =======================
// BUTTON + ENTER KEY
// =======================
document.getElementById("send-btn").onclick = sendMessage;
document.getElementById("user-input").addEventListener("keypress", e => {
    if (e.key === "Enter") sendMessage();
});