let selectedImage = null;

// Show image preview when user selects a file
function previewImage(event) {
    const file = event.target.files[0];
    if (!file) return;

    selectedImage = file;

    const preview = document.getElementById("imagePreview");
    const previewImg = document.getElementById("previewImg");

    previewImg.src = URL.createObjectURL(file);
    preview.classList.remove("hidden");
}

// Remove selected image
function removeImage() {
    selectedImage = null;
    document.getElementById("imageInput").value = "";
    document.getElementById("imagePreview").classList.add("hidden");
}

// Send message on Enter key
function handleKey(event) {
    if (event.key === "Enter") sendMessage();
}

// Add a message bubble to the chat
function addMessage(text, type) {
    const chatBox = document.getElementById("chatBox");
    const div = document.createElement("div");
    div.classList.add("message", `${type}-message`);

    if (type === "user" && selectedImage) {
        div.innerHTML = `<strong>You:</strong> 🖼️ [Image] ${text}`;
    } else if (type === "user") {
        div.innerHTML = `<strong>You:</strong> ${text}`;
    } else if (type === "assistant") {
        div.innerHTML = `<strong>Assistant:</strong> ${text}`;
    } else {
        div.innerHTML = text;
    }

    chatBox.appendChild(div);
    chatBox.scrollTop = chatBox.scrollHeight; // Auto scroll down
}

// Main send function
async function sendMessage() {
    const input = document.getElementById("userMessage");
    const userText = input.value.trim();

    // Must have text or image
    if (!userText && !selectedImage) return;

    // Show user message
    addMessage(userText || "(no text)", "user");
    input.value = "";

    // Show thinking indicator
    const chatBox = document.getElementById("chatBox");
    const thinking = document.createElement("div");
    thinking.classList.add("message", "thinking");
    thinking.id = "thinking";
    thinking.textContent = "Assistant is thinking...";
    chatBox.appendChild(thinking);
    chatBox.scrollTop = chatBox.scrollHeight;

    // Build form data (text + optional image)
    const formData = new FormData();
    formData.append("message", userText);
    if (selectedImage) {
        formData.append("image", selectedImage);
    }

    try {
        const res = await fetch("/chat", {
            method: "POST",
            body: formData
        });

        const data = await res.json();

        // Remove thinking indicator
        document.getElementById("thinking").remove();

        // Show response
        addMessage(data.response, "assistant");

    } catch (error) {
        document.getElementById("thinking").remove();
        addMessage("❌ Error connecting to server. Is Flask running?", "error");
    }

    // Clear image after sending
    removeImage();
}

// Clear chat history
async function clearChat() {
    await fetch("/clear", { method: "POST" });

    const chatBox = document.getElementById("chatBox");
    chatBox.innerHTML = `
        <div class="message assistant-message">
            <strong>Assistant:</strong> Chat cleared! Let's start fresh 😊
        </div>`;
}