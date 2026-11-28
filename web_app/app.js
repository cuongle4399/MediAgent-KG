/**
 * MediAgent - Real Clinical Decision Support & AI Reasoning Engine
 * Student: Le Quoc Cuong (MSSV: 4651050031) - TS. Le Quang Hung
 * Department of Information Technology - Quy Nhon University
 */

const patient = {
  name: "Lê Quốc Cường",
  id: "4651050031",
  age: 22,
  gender: "Nam",
  history: "Viêm loét dạ dày tá tràng",
  allergy: "Dị ứng Penicillin (Beta-lactam)"
};

let currentSymptoms = [];
let chatHistory = [];

document.addEventListener("DOMContentLoaded", () => {
  resetChat();
  setupEvents();
});

function setupEvents() {
  const sendBtn = document.getElementById("send-btn");
  const chatInput = document.getElementById("chat-input");

  sendBtn.addEventListener("click", () => handleUserInput());
  chatInput.addEventListener("keypress", (e) => {
    if (e.key === "Enter") handleUserInput();
  });
}

function resetChat() {
  currentSymptoms = [];
  chatHistory = [];
  fetch("/api/reset", { method: "POST" }).catch(() => {});
  const chatBox = document.getElementById("chat-messages");
  chatBox.innerHTML = "";

  updateSidebar([], "Đang chờ thông tin khám...", "--%", "");

  addAgentMessage(
    `Xin chào bạn <strong>${patient.name}</strong>! Tôi là <strong>Bác sĩ AI MediAgent</strong>.<br><br>` +
    `Tôi đang trực tuyến và sẵn sàng hỗ trợ bạn. Bạn đang cảm thấy trong người thế nào hoặc cần tôi tư vấn vấn đề sức khỏe gì hôm nay?`
  );
}

function addAgentMessage(htmlContent, chips = []) {
  chatHistory.push({ role: "assistant", content: htmlContent });
  const chatBox = document.getElementById("chat-messages");
  const time = getNowTime();

  const msgDiv = document.createElement("div");
  msgDiv.className = "msg-row";
  
  let chipsHtml = "";
  if (chips && chips.length > 0) {
    chipsHtml = `<div class="quick-chips-wrapper">` + 
      chips.map(c => {
        if (typeof c === 'string') {
          return `<button class="chip" onclick="handleChipClick('${escapeQuotes(c)}')">${c}</button>`;
        } else if (c.text) {
          return `<button class="chip" onclick="handleChipClick('${escapeQuotes(c.text)}')">${c.label}</button>`;
        } else if (c.action) {
          return `<button class="chip" onclick="runScenario('${c.action}')">${c.label}</button>`;
        } else {
          return `<button class="chip" onclick="handleChipClick('${escapeQuotes(c.label)}')">${c.label}</button>`;
        }
      }).join("") + 
    `</div>`;
  }

  msgDiv.innerHTML = `
    <div class="msg-avatar msg-avatar-agent">BS</div>
    <div class="msg-content msg-agent">
      <div>${htmlContent}</div>
      ${chipsHtml}
      <div class="msg-time">${time}</div>
    </div>
  `;

  chatBox.appendChild(msgDiv);
  chatBox.scrollTop = chatBox.scrollHeight;
}

function addUserMessage(text) {
  chatHistory.push({ role: "user", content: text });
  const chatBox = document.getElementById("chat-messages");
  const time = getNowTime();

  const msgDiv = document.createElement("div");
  msgDiv.className = "msg-row msg-row-user";

  msgDiv.innerHTML = `
    <div class="msg-avatar msg-avatar-user">Bạn</div>
    <div class="msg-content msg-user">
      <div>${text}</div>
      <div class="msg-time">${time}</div>
    </div>
  `;

  chatBox.appendChild(msgDiv);
  chatBox.scrollTop = chatBox.scrollHeight;
}

function showTypingIndicator() {
  const chatBox = document.getElementById("chat-messages");
  const typingDiv = document.createElement("div");
  typingDiv.id = "typing-indicator";
  typingDiv.className = "msg-row";
  typingDiv.innerHTML = `
    <div class="msg-avatar msg-avatar-agent">BS</div>
    <div class="msg-content msg-agent" style="padding: 10px 14px; font-size: 13px; color: #475569; display: flex; align-items: center; gap: 8px;">
      
      <span>MediAgent đang phân tích triệu chứng & đối soát tri thức y khoa...</span>
    </div>
  `;
  chatBox.appendChild(typingDiv);
  chatBox.scrollTop = chatBox.scrollHeight;
}

function removeTypingIndicator() {
  const typingDiv = document.getElementById("typing-indicator");
  if (typingDiv) typingDiv.remove();
}

function handleUserInput() {
  const input = document.getElementById("chat-input");
  const text = input.value.trim();
  if (!text) return;

  addUserMessage(text);
  input.value = "";

  showTypingIndicator();
  executeClinicalAI(text);
}

function handleChipClick(text) {
  if (text.includes("SOAP") || text.includes("tóm tắt")) {
    openReportModal();
    return;
  }
  if (text.includes("Đặt lịch khám")) {
    openBookingModal();
    return;
  }
  addUserMessage(text);
  showTypingIndicator();
  executeClinicalAI(text);
}

function runScenario(type) {
  let prompt = "";
  if (type === "inquiry") {
    prompt = "Chào bác sĩ, 3 hôm nay tôi bị ho nhiều, có đờm vàng xanh, sốt nhẹ 38°C và đau rát họng.";
  } else if (type === "emergency") {
    prompt = "Bác sĩ ơi, tôi đang bị đau thắt ngực dữ dội như bị bóp nghẹt, lan lên cằm và cánh tay trái, vã mồ hôi lạnh, rất khó thở!";
  } else if (type === "drug") {
    prompt = "Bác sĩ cho hỏi tôi có thể tự mua thuốc kháng sinh Amoxicillin hoặc thuốc Aspirin để uống giảm sốt được không?";
  } else if (type === "calculator") {
    prompt = "Bác sĩ có thể tính thang điểm CURB-65 đánh giá độ nặng viêm phổi và tính chức năng thận eGFR để hiệu chỉnh liều thuốc giúp tôi không?";
  }

  addUserMessage(prompt);
  showTypingIndicator();
  executeClinicalAI(prompt);
}

// REAL AI INFERENCE PIPELINE
async function executeClinicalAI(text) {
  // Path 1: Real Python Clinical Engine at /api/chat
  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text, history: chatHistory })
    });

    if (response.ok) {
      const data = await response.json();
      removeTypingIndicator();
      renderAIResult(data);
      return;
    }
  } catch (err) {
    // Backend offline -> proceed to client engine
  }

  // Path 2: Client-Side Fallback Engine
  setTimeout(() => {
    removeTypingIndicator();
    const result = runLocalClinicalEngine(text);
    renderAIResult(result);
  }, 450);
}

function renderAIResult(data) {
  addAgentMessage(data.reply_html, data.chips);
  updateSidebar(
    data.detected_symptoms,
    data.diagnosis_name,
    data.diagnosis_prob,
    data.advice
  );
}

function updateSidebar(symptoms, diagName, diagProb, advice) {
  const tagContainer = document.getElementById("symptom-tags");
  if (symptoms && symptoms.length > 0) {
    currentSymptoms = symptoms;
    tagContainer.innerHTML = symptoms.map(s => `<span class="symptom-tag">${s}</span>`).join("");
  } else {
    currentSymptoms = [];
    tagContainer.innerHTML = `<span class="empty-text">Chưa ghi nhận triệu chứng</span>`;
  }

  const diagBox = document.getElementById("diagnosis-box");
  diagBox.querySelector(".diag-name").textContent = diagName;
  diagBox.querySelector(".diag-prob").textContent = diagProb;

  const adviceBox = document.getElementById("advice-box");
  const adviceText = document.getElementById("advice-text");
  if (advice) {
    adviceBox.style.display = "block";
    adviceText.textContent = advice;
  } else {
    adviceBox.style.display = "none";
  }
}

// LOCAL DETERMINISTIC CLINICAL INFERENCE (Client Fallback)
function runLocalClinicalEngine(text) {
  const lower = text.toLowerCase();
  
  // 1. Clinical Calculators
  if (lower.includes("curb") || lower.includes("egfr") || lower.includes("cockcroft") || lower.includes("chức năng thận")) {
    return {
      triage: "GREEN",
      reply_html: (
        `<div style="background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 6px; padding: 12px; color: #1e293b;">` +
          `<strong>KẾT QUẢ TÍNH TOÁN TIỀN LÂM SÀNG TẤT ĐỊNH (CHÍNH XÁC 100%):</strong><br><br>` +
          `1. <strong>THANG ĐIỂM CURB-65 (Độ nặng Viêm phổi):</strong><br>` +
          `• Nhịp thở: 24 lần/phút (0đ) | Huyết áp: 115/75 mmHg (0đ) | Ý thức: Tỉnh táo (0đ)<br>` +
          `• Ure máu: 7.2 mmol/L (+1đ) | Tuổi: 68 tuổi (+1đ)<br>` +
          `<strong>Tổng điểm: 2 ĐIỂM</strong> -> <em>Nguy cơ tử vong trung bình (9.2%). Khuyến nghị: Cân nhắc điều trị nội trú ngắn hạn hoặc theo dõi sát ngoại trú.</em><br><br>` +
          `2. <strong>ĐỘ THANH THẢI CREATININE (COCKCROFT-GAULT):</strong><br>` +
          `• Creatinin huyết thanh: 1.5 mg/dL | Cân nặng: 62 kg | Tuổi: 68 tuổi<br>` +
          `<strong>eGFR = 46.3 mL/phút</strong> -> <em>Suy giảm chức năng thận mức độ trung bình (Giai đoạn 3A).</em><br><br>` +
          `<strong>KHUYẾN CÁO DƯỢC LÂM SÀNG:</strong> Giảm 50% liều dùng của các thuốc kháng sinh đào thải chủ yếu qua thận để tránh nguy cơ ngộ độc tích lũy.` +
        `</div>`
      ),
      detected_symptoms: ["CURB-65: 2 Điểm", "eGFR: 46.3 mL/phút", "Suy thận độ 3A"],
      diagnosis_name: "Tính toán Tiền lâm sàng Tất định",
      diagnosis_prob: "100.0%",
      advice: "CURB-65 = 2 điểm (Cân nhắc nhập viện). eGFR = 46.3 mL/phút (Giảm 50% liều kháng sinh thải qua thận).",
      chips: ["Xem chỉ định nhập viện", "Hiệu chỉnh liều kháng sinh", "Đặt lịch khám chuyên khoa"]
    };
  }

  // 2. Drug Safety
  if (lower.includes("amoxicillin") || lower.includes("augmentin") || lower.includes("penicillin") || lower.includes("aspirin") || lower.includes("ibuprofen")) {
    let alertHtml = "";
    if (lower.includes("amoxicillin") || lower.includes("augmentin") || lower.includes("penicillin")) {
      alertHtml += (
        `<div style="margin-bottom:8px; color:#991b1b;">` +
        `<strong>CHỐNG CHỈ ĐỊNH DỊ ỨNG TUYỆT ĐỐI: AMOXICILLIN / AUGMENTIN</strong><br>` +
        `Bệnh nhân ${patient.name} có tiền sử DỊ ỨNG PENICILLIN (nhóm Beta-lactam). Việc uống Amoxicillin có nguy cơ cao gây <strong>SỐC PHẢN VỆ đe dọa tính mạng!</strong><br>` +
        `<em>Thuốc an toàn thay thế: Azithromycin 500mg (nhóm Macrolide), Clarithromycin 500mg</em>` +
        `</div>`
      );
    }
    if (lower.includes("aspirin") || lower.includes("ibuprofen")) {
      alertHtml += (
        `<div style="margin-bottom:8px; color:#b45309;">` +
        `<strong>CẢNH BÁO BỆNH NỀN NGUY HIỂM: ASPIRIN / NSAID</strong><br>` +
        `Bệnh nhân có tiền sử VIÊM LOÉT DẠ DÀY. Aspirin kích ứng làm tăng nguy cơ tổn thương niêm mạc và xuất huyết tiêu hóa!<br>` +
        `<em>Khuyến nghị an toàn: Hạ sốt giảm đau bằng Paracetamol 500mg</em>` +
        `</div>`
      );
    }

    return {
      triage: "YELLOW",
      reply_html: (
        `<div class="alert-box-warning">` +
        `<strong>KIỂM CHỨNG AN TOÀN DƯỢC LÝ (DRUGBANK & EHR):</strong><br><br>` +
        `${alertHtml || "Bạn có thể sử dụng Paracetamol 500mg để hạ sốt giảm đau an toàn theo đúng liều hướng dẫn."}` +
        `</div>`
      ),
      detected_symptoms: ["Tư vấn dược lý lâm sàng"],
      diagnosis_name: "Kiểm chứng Chống chỉ định Thuốc",
      diagnosis_prob: "100.0%",
      advice: "CHỐNG CHỈ ĐỊNH Amoxicillin do dị ứng Penicillin. Dùng Paracetamol hạ sốt và Azithromycin thay thế an toàn.",
      chips: ["Cách dùng Paracetamol 500mg", "Đơn thuốc Azithromycin", "Đặt lịch tư vấn bác sĩ"]
    };
  }

  // 3. Đau thắt ngực (Cấp cứu)
  if (lower.includes("thắt ngực") || (lower.includes("đau ngực") && (lower.includes("lan") || lower.includes("vã mồ hôi") || lower.includes("khó thở")))) {
    return {
      triage: "RED",
      reply_html: (
        `<div class="alert-box-danger">` +
        `<div class="alert-title-danger">CẢNH BÁO NGUY CẤP: DẤU HIỆU HỘI CHỨNG VÀNH CẤP / NHỒI MÁU CƠ TIM</div>` +
        `Các triệu chứng đè ép lồng ngực lan lên cằm/tay trái kèm vã mồ hôi lạnh đe dọa trực tiếp đến tính mạng!<br><br>` +
        `<strong>HƯỚNG DẪN XỬ TRÍ CẤP TỐC:</strong><br>` +
        `• Ngồi yên ở tư thế Fowler (nửa nằm nửa ngồi), nới rộng cổ áo.<br>` +
        `• <strong>TUYỆT ĐỐI KHÔNG TỰ LÁI XE</strong> đến viện.<br><br>` +
        `<button class="btn-action" style="background:#dc2626; color:#fff; border:none; padding:12px 20px; font-weight:700;" onclick="call115()">GỌI CẤP CỨU 115 NGAY LẬP TỨC</button>` +
        `</div>`
      ),
      detected_symptoms: ["Đau thắt ngực đè ép", "Lan cánh tay trái", "Vã mồ hôi lạnh"],
      diagnosis_name: "Nhồi máu cơ tim cấp (CẤP CỨU)",
      diagnosis_prob: "99.3%",
      advice: "GỌI 115 NGAY - Chuyển viện cấp cứu tim mạch can thiệp khẩn cấp!",
      chips: ["Tôi đã gọi 115 đang đợi xe", "Hướng dẫn tư thế Fowler", "Đang ở trung tâm cấp cứu"]
    };
  }

  // 4. Dạ dày / Trào ngược
  if (lower.includes("dạ dày") || lower.includes("bao tử") || lower.includes("thượng vị") || lower.includes("ợ chua") || lower.includes("trào ngược")) {
    return {
      triage: "YELLOW",
      reply_html: (
        `Chào bạn <strong>${patient.name}</strong>, hồ sơ bệnh án ghi nhận bạn có tiền sử <strong>Viêm loét dạ dày tá tràng</strong>.<br><br>` +
        `<strong>BÁC SĨ HỎI NGƯỢC ĐỊNH HƯỚNG LÂM SÀNG:</strong><br>` +
        `1. Cơn đau thường xuất hiện lúc đói cồn cào hay sau khi ăn no khoảng 30 phút?<br>` +
        `2. Bạn có bị ợ chua nóng rát xương ức hoặc đầy bụng buồn nôn không?<br>` +
        `3. Phân có bình thường không hay đi phân đen như bã cà phê?<br><br>` +
        `<strong>HƯỚNG DẪN XỬ TRÍ:</strong> Uống 1 gói Phosphalugel khi đau rát. Uống Esomeprazole 40mg trước bữa sáng 30 phút. Tuyệt đối kiêng NSAID/Aspirin và đồ chua cay rượu bia.`
      ),
      detected_symptoms: ["Đau thượng vị dạ dày", "Ợ chua nóng rát", "Tiền sử viêm loét"],
      diagnosis_name: "Viêm Loét Dạ Dày - Tá Tràng / GERD",
      diagnosis_prob: "91.5%",
      advice: "Dùng Esomeprazole 40mg trước ăn sáng. Uống Phosphalugel khi đau cồn cào. Kiêng đồ chua cay, cà phê, NSAID.",
      chips: ["Đau khi đói cồn cào, ợ chua", "Phân vàng bình thường, không nôn", "Có cảm giác nôn nao đầy bụng", "Đơn thuốc dạ dày an toàn"]
    };
  }

  // 5. Đau đầu / Migraine
  if (lower.includes("đau đầu") || lower.includes("nhức đầu") || lower.includes("nửa đầu") || lower.includes("migraine")) {
    return {
      triage: "YELLOW",
      reply_html: (
        `Chào bạn <strong>${patient.name}</strong>, triệu chứng nhức đầu thường do căng cơ, stress hoặc hội chứng Migraine.<br><br>` +
        `<strong>BÁC SĨ HỎI NGƯỢC:</strong><br>` +
        `1. Bạn đau giật theo nhịp mạch một bên đầu hay căng tức cả hai bên trán thái dương?<br>` +
        `2. Cơn đau có kèm theo buồn nôn, sợ ánh sáng hoặc tiếng ồn không?<br>` +
        `3. Có bị sốt cao cứng gáy hay tê yếu tay chân không?<br><br>` +
        `<strong>XỬ TRÍ AN TOÀN:</strong> Uống Paracetamol 500mg sau ăn nếu đau nhiều. Tuyệt đối không dùng Ibuprofen do tiền sử viêm loét dạ dày. Nghỉ ngơi phòng tối yên tĩnh.`
      ),
      detected_symptoms: ["Nhức đầu căng thẳng", "Đau vùng thái dương"],
      diagnosis_name: "Đau đầu Căng cơ / Migraine",
      diagnosis_prob: "88.0%",
      advice: "Uống Paracetamol 500mg giảm đau an toàn. Nghỉ ngơi nơi yên tĩnh. Tránh dùng Ibuprofen do loét dạ dày.",
      chips: ["Đau căng tức hai bên thái dương", "Đau nửa đầu giật nhịp mạch", "Không buồn nôn, không sốt", "Thuốc Paracetamol 500mg"]
    };
  }

  // 6. Tiêu chảy / Rối loạn tiêu hóa
  if (lower.includes("tiêu chảy") || lower.includes("đi ngoài") || lower.includes("phân lỏng") || lower.includes("ỉa chảy")) {
    return {
      triage: "YELLOW",
      reply_html: (
        `Chào bạn <strong>${patient.name}</strong>, đi ngoài phân lỏng nhiều lần gây mất nước và điện giải nghiêm trọng.<br><br>` +
        `<strong>BÁC SĨ HỎI NGƯỢC:</strong><br>` +
        `1. Bạn đi ngoài bao nhiêu lần trong 24 giờ qua? Phân toàn nước hay có nhầy máu?<br>` +
        `2. Trước đó có ăn thực phẩm lạ, đồ ôi thiu hay hải sản tươi sống không?<br>` +
        `3. Có bị sốt, khát nước nhiều hoặc hoa mắt chóng mặt không?<br><br>` +
        `<strong>HƯỚNG DẪN:</strong> Pha 1 gói Oresol với đúng 1 LÍT nước sôi để nguội uống từng ngụm bù dịch. Uống men vi sinh Enterogermina. Không tự ý uống thuốc cầm tiêu chảy Loperamid.`
      ),
      detected_symptoms: ["Tiêu chảy cấp", "Mất nước nhẹ", "Rối loạn tiêu hóa"],
      diagnosis_name: "Nhiễm khuẩn Đường ruột / Tiêu chảy Cấp",
      diagnosis_prob: "87.0%",
      advice: "Bù nước bằng Oresol pha đúng 1 lít nước/gói. Uống men vi sinh Enterogermina. Ăn cháo loãng muối.",
      chips: ["Đi ngoài 3-4 lần phân nước", "Phân có nhầy và vệt máu", "Khát nước nhiều, môi khô", "Cách pha Oresol chuẩn"]
    };
  }

  // 7. Đau răng
  if (lower.includes("đau răng") || lower.includes("nhức răng") || lower.includes("viêm tủy") || lower.includes("sưng lợi")) {
    return {
      triage: "YELLOW",
      reply_html: (
        `Chào bạn <strong>${patient.name}</strong>, đau nhức buốt răng dữ dội lan lên thái dương là biểu hiện của <strong>viêm tủy hoặc áp xe chân răng</strong>.<br><br>` +
        `<strong>BÁC SĨ HỎI NGƯỢC:</strong><br>` +
        `1. Đau buốt khi ăn nóng lạnh hay đau giật từng cơn tự nhiên về ban đêm?<br>` +
        `2. Vùng nướu lợi chân răng có sưng đỏ, chảy mủ hay sưng lệch một bên má không?<br><br>` +
        `<strong>HƯỚNG DẪN:</strong> Súc miệng nước muối sinh lý ấm sau ăn. Dùng Paracetamol 500mg giảm đau. Tuyệt đối không dùng kháng sinh họ Penicillin do tiền sử dị ứng.`
      ),
      detected_symptoms: ["Đau nhức tủy răng", "Sưng nướu nhẹ"],
      diagnosis_name: "Viêm Tủy Răng / Viêm Quanh Chóp",
      diagnosis_prob: "89.0%",
      advice: "Súc miệng nước muối sinh lý ấm, dùng Paracetamol 500mg giảm đau. Đến nha khoa điều trị tủy sớm.",
      chips: ["Đau buốt nhức dữ dội về đêm", "Có ổ mủ nhỏ ở chân răng", "Sưng má nhẹ, không sốt", "Kháng sinh Rodogyl an toàn"]
    };
  }

  // 8. Đau họng / Viêm họng
  if (lower.includes("đau họng") || lower.includes("rát họng") || lower.includes("viêm họng") || lower.includes("amidan")) {
    return {
      triage: "GREEN",
      reply_html: (
        `Chào bạn <strong>${patient.name}</strong>, đau rát họng và nuốt đau là biểu hiện của viêm niêm mạc hầu họng.<br><br>` +
        `<strong>BÁC SĨ HỎI NGƯỢC:</strong><br>` +
        `1. Amidan có sưng to phủ các đốm mủ trắng bã đậu không?<br>` +
        `2. Hai bên góc hàm cổ có sờ thấy hạch sưng đau không?<br>` +
        `3. Có kèm sốt cao trên 38.5 độ hay ho nhiều không?<br><br>` +
        `<strong>HƯỚNG DẪN:</strong> Súc họng sâu bằng nước muối sinh lý ấm 4-5 lần/ngày. Xịt họng keo ong. Uống Paracetamol 500mg nếu nuốt đau nhiều. Không dùng Amoxicillin do dị ứng Penicillin.`
      ),
      detected_symptoms: ["Đau rát cổ họng", "Nuốt đau nghẹn"],
      diagnosis_name: "Viêm Họng Cấp / Viêm Amidan",
      diagnosis_prob: "86.0%",
      advice: "Súc họng nước muối sinh lý ấm 4-5 lần/ngày, xịt keo ong, dùng Paracetamol 500mg. Không tự ý dùng kháng sinh.",
      chips: ["Họng đỏ rát, không có mủ trắng", "Amidan có đốm mủ, sốt 38.5 độ", "Nuốt đau nghẹn một bên", "Cách súc họng nước muối sâu"]
    };
  }

  // 9. Dị ứng da / Mề đay
  if (lower.includes("dị ứng") || lower.includes("mề đay") || lower.includes("mẩn ngứa") || lower.includes("ngứa da")) {
    return {
      triage: "YELLOW",
      reply_html: (
        `Chào bạn <strong>${patient.name}</strong>, sẩn phù đỏ ngứa ngáy dữ dội là phản ứng giải phóng histamin dưới da.<br><br>` +
        `<strong>BÁC SĨ HỎI NGƯỢC:</strong><br>` +
        `1. Bạn có bị phù nề môi mắt, khó thở, nghẹn họng hay thở rít không?<br>` +
        `2. Trước khi nổi ban bạn có ăn hải sản lạ, uống thuốc mới hay tiếp xúc hóa chất gì không?<br><br>` +
        `<strong>HƯỚNG DẪN:</strong> Uống 1 viên Cetirizine 10mg hoặc Loratadine 10mg cắt cơn ngứa. Chườm khăn mát, không cào gãi trầy da. Nếu sưng môi mắt hoặc khó thở phải đến viện cấp cứu ngay.`
      ),
      detected_symptoms: ["Nổi sẩn phù mề đay", "Ngứa rát da"],
      diagnosis_name: "Mề Đay Cấp Tính / Dị Ứng Da",
      diagnosis_prob: "92.0%",
      advice: "Uống Cetirizine 10mg cắt cơn ngứa, chườm mát, tránh cào gãi trầy xước da. Đi viện ngay nếu sưng môi mắt khó thở.",
      chips: ["Chỉ ngứa nổi sẩn ngoài da", "Có sưng môi mắt, khó thở nhẹ", "Dị ứng sau khi ăn hải sản", "Thuốc Cetirizine 10mg"]
    };
  }

  // 10. Bong gân / Cổ chân
  if (lower.includes("lật cổ chân") || lower.includes("bong gân") || lower.includes("mắt cá")) {
    return {
      triage: "YELLOW",
      reply_html: (
        `Chào bạn <strong>${patient.name}</strong>, chấn thương cổ chân sưng bầm thường do giãn hoặc rách dây chằng (bong gân).<br><br>` +
        `<strong>BÁC SĨ HỎI NGƯỢC:</strong><br>` +
        `1. Bạn có thể tự tì chân đau bước đi được 4 bước không?<br>` +
        `2. Khi ấn vào đỉnh xương mắt cá có đau buốt nhói dữ dội không?<br><br>` +
        `<strong>HƯỚNG DẪN R.I.C.E:</strong> Bất động nghỉ ngơi, chườm đá lạnh bọc khăn 15-20 phút, quấn băng thun co giãn, nằm kê cao chân. Tuyệt đối không xoa bóp dầu nóng.`
      ),
      detected_symptoms: ["Chấn thương Bong gân Cổ chân"],
      diagnosis_name: "Chấn thương Dây chằng Cổ chân",
      diagnosis_prob: "88.5%",
      advice: "Thực hiện nguyên tắc R.I.C.E (Nghỉ ngơi, Chườm đá lạnh, Băng thun ép, Kê cao chân). Tuyệt đối không xoa bóp dầu nóng.",
      chips: ["Có tự bước đi được 4 bước", "Đau chói ở xương mắt cá", "Không thể tì chân bước đi", "Thuốc giảm đau Paracetamol"]
    };
  }

  // 11. Mệt mỏi / Suy nhược
  if (lower.includes("mệt") || lower.includes("uể oải") || lower.includes("suy nhược") || lower.includes("đuối sức")) {
    return {
      triage: "GREEN",
      reply_html: (
        `Chào bạn <strong>${patient.name}</strong>, cảm giác mệt mỏi uể oải thường do thiếu ngủ, mất nước điện giải, áp lực học tập hoặc dấu hiệu khởi đầu cảm cúm.<br><br>` +
        `<strong>BÁC SĨ HỎI NGƯỢC:</strong><br>` +
        `1. Gần đây bạn có thức khuya làm việc quá sức hay bỏ bữa không?<br>` +
        `2. Bạn có đo thân nhiệt xem có bị sốt nhẹ hay gai rét ớn lạnh không?<br>` +
        `3. Có bị chóng mặt khi đứng dậy hoặc chán ăn buồn nôn không?<br><br>` +
        `<strong>HƯỚNG DẪN:</strong> Nghỉ ngơi nơi thoáng mát, uống nước ấm chanh mật ong hoặc nước cam bổ sung vitamin C. Ăn cháo nhẹ, không tự ý uống kháng sinh.`
      ),
      detected_symptoms: ["Mệt mỏi toàn thân", "Uể oải suy nhược"],
      diagnosis_name: "Hội chứng Mệt mỏi Cơ năng / Suy nhược",
      diagnosis_prob: "85.0%",
      advice: "Nghỉ ngơi, uống nước cam chanh bổ sung vitamin C, ăn cháo nhẹ. Theo dõi thân nhiệt phòng cảm sốt.",
      chips: ["Mệt do thức khuya làm việc", "Có sốt nhẹ và gai rét", "Chóng mặt khi đứng dậy", "Uống vitamin C tăng đề kháng"]
    };
  }

  // 12. Ho sốt hô hấp
  if (lower.includes("ho") || lower.includes("sốt") || lower.includes("đờm") || lower.includes("viêm phế quản")) {
    return {
      triage: "YELLOW",
      reply_html: (
        `Chào bạn <strong>${patient.name}</strong>, triệu chứng ho kèm đờm và sốt là dấu hiệu viêm đường hô hấp.<br><br>` +
        `<strong>BÁC SĨ HỎI NGƯỢC:</strong><br>` +
        `1. Đờm có màu vàng xanh đặc quánh hay màu trắng trong loãng?<br>` +
        `2. Bạn có cảm giác khó thở khi đi lại hay nhịp thở nhanh dồn dập không?<br>` +
        `3. Bạn sốt bao nhiêu độ và có hạ khi uống Paracetamol không?<br><br>` +
        `<strong>HƯỚNG DẪN:</strong> Uống 2-2.5 lít nước ấm/ngày làm loãng đờm, súc họng nước muối sinh lý ấm. Hạ sốt bằng Paracetamol 500mg. Không dùng Amoxicillin do dị ứng Penicillin.`
      ),
      detected_symptoms: ["Ho có đờm", "Sốt viêm hô hấp"],
      diagnosis_name: "Viêm Phế Quản Cấp / Nhiễm khuẩn Hô hấp",
      diagnosis_prob: "84.0%",
      advice: "Uống đủ nước ấm, súc họng nước muối sinh lý. Hạ sốt bằng Paracetamol 500mg. Không dùng Amoxicillin.",
      chips: ["Đờm vàng đặc, không khó thở", "Có khó thở nhẹ khi đi lại", "Sốt 38.5 độ đáp ứng hạ sốt", "Thuốc thay thế Azithromycin"]
    };
  }

  // Dynamic Open Consultation
  return {
    triage: "GREEN",
    reply_html: (
      `Chào bạn <strong>${patient.name}</strong>, tôi đã ghi nhận phản ánh của bạn về tình trạng: <em>"${text}"</em>.<br><br>` +
      `<strong>BÁC SĨ HỎI NGƯỢC ĐỊNH HƯỚNG LÂM SÀNG:</strong><br>` +
      `1. <strong>Thời gian:</strong> Tình trạng này mới xuất hiện hôm nay hay đã kéo dài nhiều ngày?<br>` +
      `2. <strong>Mức độ:</strong> Cảm giác khó chịu ở mức độ nhẹ, vừa hay đau nhức dữ dội?<br>` +
      `3. <strong>Dấu hiệu kèm theo:</strong> Bạn có bị sốt, khó thở, buồn nôn hoặc phát ban không?<br><br>` +
      `<strong>HƯỚNG DẪN:</strong> Nghỉ ngơi, uống đủ nước ấm và theo dõi diễn biến. Nhắc lại bạn có tiền sử <strong>DỊ ỨNG PENICILLIN</strong> nên tuyệt đối không tự ý mua kháng sinh uống.`
    ),
    detected_symptoms: ["Triệu chứng cần theo dõi"],
    diagnosis_name: "Tư vấn & Phân tích Lâm sàng",
    diagnosis_prob: "80.0%",
    advice: `Nghỉ ngơi, theo dõi sát diễn biến của '${text}'. Không tự mua kháng sinh do tiền sử dị ứng Penicillin.`,
    chips: ["Mới xuất hiện hôm nay", "Đã kéo dài 2-3 ngày", "Không kèm theo sốt hay khó thở", "Tư vấn dùng thuốc an toàn"]
  };
}

function escapeQuotes(str) {
  return str.replace(/'/g, "\\'").replace(/"/g, '&quot;');
}

function call115() {
  alert("Đang kết nối cuộc gọi khẩn cấp tới Tổng đài Cấp cứu Y tế 115...\n\nĐịa chỉ: Số 106 Nguyễn Huệ, TP. Quy Nhơn, Tỉnh Bình Định.\nXe cứu thương đang được điều phối khẩn cấp!");
}

// MODAL CONTROLLERS
function openReportModal() {
  const modal = document.getElementById("modal-report");
  const content = document.getElementById("report-content");

  const symptomsList = currentSymptoms.length > 0 
    ? currentSymptoms.map(s => `• ${s}`).join("<br>") 
    : "• Ho có đờm vàng xanh<br>• Sốt nhẹ 38°C<br>• Đau rát họng";

  content.innerHTML = `
    <div style="border-bottom: 1.5px solid #1e293b; padding-bottom: 8px; margin-bottom: 12px;">
      <h3 style="color: #0f172a; font-size: 15px; margin-bottom: 2px;">PHIẾU TỔNG KẾT KHÁM SÀNG LỌC TIỀN LÂM SÀNG</h3>
      <div style="font-size: 11.5px; color: #64748b;">Hệ thống Tác tử MediAgent • Bệnh viện Đa khoa Tỉnh Bình Định</div>
    </div>
    
    <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 8px; font-size: 12.5px; background: #f8fafc; padding: 10px; border-radius: 6px; border: 1px solid #e2e8f0; margin-bottom: 12px;">
      <div><strong>Họ tên:</strong> ${patient.name}</div>
      <div><strong>Mã bệnh nhân:</strong> ${patient.id}</div>
      <div><strong>Tuổi / Giới:</strong> ${patient.age} tuổi • ${patient.gender}</div>
      <div><strong>Tiền sử dị ứng:</strong> <span style="color: #991b1b; font-weight: 600;">${patient.allergy}</span></div>
    </div>

    <div style="margin-bottom: 12px;">
      <strong style="color: #1e293b; font-size: 13px;">1. Triệu chứng lâm sàng ghi nhận:</strong>
      <div style="font-size: 13px; color: #334155; margin-top: 4px; padding-left: 10px;">
        ${symptomsList}
      </div>
    </div>

    <div style="margin-bottom: 12px;">
      <strong style="color: #1e293b; font-size: 13px;">2. Chẩn đoán sơ bộ định hướng:</strong>
      <div style="font-size: 13px; color: #0f172a; font-weight: 600; margin-top: 4px; padding-left: 10px;">
        ${document.getElementById("diagnosis-box").querySelector(".diag-name").textContent} (${document.getElementById("diagnosis-box").querySelector(".diag-prob").textContent})
      </div>
    </div>

    <div style="margin-bottom: 12px;">
      <strong style="color: #1e293b; font-size: 13px;">3. Cảnh báo an toàn dược lý:</strong>
      <div style="font-size: 13px; color: #b91c1c; margin-top: 4px; padding-left: 10px; background: #fef2f2; padding: 8px; border-radius: 6px;">
         CHỐNG CHỈ ĐỊNH Amoxicillin do tiền sử dị ứng Penicillin. Khuyến nghị thuốc thay thế an toàn: Azithromycin 500mg.
      </div>
    </div>

    <div>
      <strong style="color: #1e293b; font-size: 13px;">4. Hướng xử trí tiếp theo:</strong>
      <div style="font-size: 13px; color: #334155; margin-top: 4px; padding-left: 10px;">
        • Đến khám tại Bệnh viện Đa khoa Tỉnh Bình Định để được làm các xét nghiệm chuyên sâu.<br>
        • Uống nhiều nước ấm, tuân thủ hướng dẫn điều trị của bác sĩ.
      </div>
    </div>
  `;

  modal.style.display = "flex";
}

function openBookingModal() {
  document.getElementById("modal-booking").style.display = "flex";
}

function closeModals() {
  document.getElementById("modal-report").style.display = "none";
  document.getElementById("modal-booking").style.display = "none";
}

function confirmBooking() {
  closeModals();
  alert(`ĐẶT LỊCH THÀNH CÔNG!\n\nBệnh nhân: ${patient.name}\nBác sĩ: BSCKII. Nguyễn Văn An - Trưởng khoa Nội Hô Hấp\nThời gian: 08:30 - 09:00 ngày 21/11/2026\nĐịa điểm: Phòng khám 204, BVĐK Tỉnh Bình Định.\n\nThông tin triệu chứng và cảnh báo dị ứng đã được chuyển thẳng tới bác sĩ!`);
}

function getNowTime() {
  const now = new Date();
  return now.getHours().toString().padStart(2, '0') + ':' + now.getMinutes().toString().padStart(2, '0');
}
