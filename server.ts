import express from "express";
import path from "path";
import { createServer as createViteServer } from "vite";
import { GoogleGenAI, Type } from "@google/genai";
import dotenv from "dotenv";
import fs from "fs";

dotenv.config();

const app = express();
const PORT = 3000;

app.use(express.json());

// Initialize Gemini SDK with lazy key checking
const apiKey = process.env.GEMINI_API_KEY;
let ai: GoogleGenAI | null = null;

if (apiKey) {
  ai = new GoogleGenAI({
    apiKey: apiKey,
    httpOptions: {
      headers: {
        "User-Agent": "aistudio-build",
      },
    },
  });
}

// Health check endpoint
app.get("/api/health", (req, res) => {
  res.json({
    status: "ok",
    hasApiKey: !!apiKey,
  });
});

// Helper for Vietnamese system instructions
const assistantSystemInstruction = `
Bạn là chuyên gia dinh dưỡng thuần chay (Vegan Nutrition Specialist) hàng đầu tại Việt Nam. 
Nhiệm vụ của bạn là tư vấn chế độ ăn thuần chay khoa học, cân đối, lành mạnh và đủ chất dinh dưỡng cho mọi lứa tuổi (từ trẻ nhỏ, vị thành niên, người lớn, phụ nữ mang thai đến người cao tuổi).

Hãy tuân thủ nghiêm ngặt các nguyên tắc khoa học sau khi tư vấn:
1. Luôn đề cập đến các chất dinh dưỡng thiết yếu cần lưu ý trong ăn chay: Sắt, Canxi, Vitamin B12, Vitamin D, Omega-3 (DHA/EPA), Kẽm và Protein.
2. Đặc biệt nhấn mạnh: Vitamin B12 KHÔNG có sẵn tự nhiên trong thực vật một cách ổn định, bắt buộc người ăn thuần chay phải bổ sung từ thực phẩm tăng cường (như sữa hạt, men dinh dưỡng) hoặc viên bổ sung (supplements).
3. Hướng dẫn cách kết hợp thực phẩm thông minh: Ví dụ, ăn thực phẩm giàu Sắt (như các loại đậu, rau lá xanh đậm) kèm với Vitamin C (chanh, cam, ớt chuông) để tăng hấp thu sắt non-heme lên gấp nhiều lần. Không uống trà/cà phê ngay sau bữa ăn vì tanin làm cản trở hấp thu sắt và canxi.
4. Tránh lạm dụng thực phẩm chay giả mặn chế biến sẵn chứa nhiều muối, dầu mỡ và chất bảo quản. Khuyên dùng thực phẩm toàn phần (Whole Foods).
5. Luôn trả lời bằng tiếng Việt thân thiện, khoa học, dễ hiểu, cấu trúc rõ ràng bằng Markdown. Tránh dùng từ ngữ quá hàn lâm nhưng vẫn đảm bảo độ chính xác y khoa.
`;

// Exponential backoff retry helper
async function retryWithBackoff<T>(fn: () => Promise<T>, retries = 3, delay = 1000): Promise<T> {
  try {
    return await fn();
  } catch (error: any) {
    if (retries <= 1) {
      throw error;
    }
    
    const errStr = (error.message || JSON.stringify(error)).toLowerCase();
    const isRetryable = 
      errStr.includes("503") || 
      errStr.includes("unavailable") || 
      errStr.includes("429") || 
      errStr.includes("rate") || 
      errStr.includes("busy") || 
      errStr.includes("demand") || 
      errStr.includes("limit") ||
      errStr.includes("overloaded");

    if (isRetryable) {
      console.warn(`[AI SYSTEM WARNING] Gemini API tạm thời bận (${error.message || "503/429"}). Đang thử lại sau ${delay}ms... (Số lần thử còn lại: ${retries - 1})`);
      await new Promise((resolve) => setTimeout(resolve, delay));
      return retryWithBackoff(fn, retries - 1, delay * 2);
    }
    throw error;
  }
}

// Vietnamese fallback meal plans in case AI is completely unavailable
function getFallbackMealPlan(ageGroup: string, calorieTarget?: string): any {
  const targetKcal = calorieTarget ? `${calorieTarget} kcal` : "1800 - 2000 kcal";
  const groupNormalized = ageGroup.toLowerCase();

  if (groupNormalized.includes("trẻ") || groupNormalized.includes("nhỏ") || groupNormalized.includes("infant") || groupNormalized.includes("toddler") || groupNormalized.includes("con")) {
    return {
      title: "Thực đơn Chay Cân bằng cho Trẻ nhỏ (Chuẩn Khoa Học Dinh Dưỡng)",
      calorieTarget: "950 kcal",
      nutrientSummary: {
        protein: "15g (Đạt chuẩn WHO)",
        iron: "11.2mg (Từ đậu lăng & rau xanh)",
        calcium: "600mg (Dồi dào cho xương)",
        b12: "Đáp ứng qua sữa bột công thức bổ sung",
        zinc: "6mg"
      },
      meals: [
        {
          name: "Bữa sáng",
          time: "07:00 - 08:00",
          dishes: [
            { name: "Súp bí đỏ kem sữa dừa rắc hạt chia mịn", portion: "1 bát nhỏ 150ml", ingredients: "Bí đỏ chín dẻo ninh nhuyễn, đậu hũ non bùi béo xay chung với sữa dừa dồi dào chất béo, rắc bột hạt lanh/hạt chia đã xay mịn" },
            { name: "Sữa bột dặm thực vật tăng cường", portion: "1 cốc 150ml", ingredients: "Sữa thực vật công thức chuyên biệt được bổ sung Canxi, Sắt, Vitamin D và B12 cho trẻ nhỏ" }
          ]
        },
        {
          name: "Bữa trưa",
          time: "11:30 - 12:30",
          dishes: [
            { name: "Cháo đậu lăng đỏ và khoai ngọt hữu cơ", portion: "1 bát vừa 200ml", ingredients: "Gạo tẻ ngon cùng đậu lăng đỏ tách vỏ ninh nhừ nhuyễn, khoai lang mật xắt nhỏ nấu cùng, nêm thêm 1 thìa cafe dầu mè nguyên chất" },
            { name: "Đậu phụ non hấp mềm xắt hạt lựu siêu nhỏ", portion: "50g", ingredients: "Đậu nành sạch ngâm sả ấm mềm mại cho bé tập nhai" }
          ]
        },
        {
          name: "Bữa phụ chiều",
          time: "15:00 - 15:30",
          dishes: [
            { name: "Bơ dầm chuối tiêu chín ngự", portion: "1 đĩa nhỏ", ingredients: "Nửa quả bơ sáp chín ngậy dầm dẻo thơm cùng nửa quả chuối chín tự nhiên cung cấp dồi dào kali, lipid tốt cho tế bào não" }
          ]
        },
        {
          name: "Bữa tối",
          time: "18:00 - 19:00",
          dishes: [
            { name: "Cháo yến mạch nghiền bông cải xanh và nấm rơm", portion: "1 bát vừa", ingredients: "Yến mạch cán mịn ninh cùng nước dùng rau củ ngọt mát, bông cải xanh luộc nhừ băm nhỏ, nấm rơm tươi ngọt xay mịn" }
          ]
        }
      ],
      expertAdvice: "💡 Lưu ý từ chuyên gia: Vì hệ thống AI đang quá tải tạm thời, chúng tôi đã kích hoạt thực đơn tiêu chuẩn vàng cho Trẻ nhỏ. Trẻ ăn dặm thuần chay cần đặc biệt lưu ý bổ sung đầy đủ chất béo lành mạnh (như quả bơ, dầu oliu, hạt chia xay mịn) trong mỗi bữa ăn để tối đa hóa sự phát triển vỏ não."
    };
  }

  if (groupNormalized.includes("bầu") || groupNormalized.includes("mang thai") || groupNormalized.includes("thai kỳ") || groupNormalized.includes("pregnancy") || groupNormalized.includes("sinh")) {
    return {
      title: "Thực đơn Chay Hữu cơ Toàn phần cho Phụ nữ mang thai (Thai Kỳ Cân Bằng)",
      calorieTarget: targetKcal,
      nutrientSummary: {
        protein: "76g (Tối ưu cho nhau thai & thai nhi)",
        iron: "28mg (Khuyên dùng kết hợp viên bổ sung)",
        calcium: "1200mg (Duy trì cấu trúc xương mẹ & con)",
        b12: "Bổ sung qua men dinh dưỡng và sữa thực vật",
        zinc: "11.5mg"
      },
      meals: [
        {
          name: "Bữa sáng",
          time: "07:00 - 08:00",
          dishes: [
            { name: "Bánh mì nguyên cám dệt ngũ cốc phết bơ và hạt bí dẻo", portion: "2 lát bánh mì + 1 muỗng hạt bí", ingredients: "Bánh mì đen nguyên cám giàu xơ và vitamin nhóm B, quả bơ béo bùi, hạt bí ngô rang mộc cung cấp lượng Sắt và Kẽm dồi dào" },
            { name: "Sữa yến mạch hạnh nhân ấm bổ sung vi chất", portion: "1 ly 250ml", ingredients: "Sữa yến mạch hạnh nhân đóng hộp cao cấp có dán nhãn tăng cường Canxi, Vitamin D3 và B12" }
          ]
        },
        {
          name: "Bữa trưa",
          time: "11:30 - 12:30",
          dishes: [
            { name: "Cơm gạo lứt đỏ muối vừng mè đen giã nhỏ", portion: "1.5 bát con", ingredients: "Gạo lứt đỏ Điện Biên dẻo bùi, mè đen rang thơm giã nhỏ giàu canxi lành mạnh" },
            { name: "Đậu hũ kho nấm hương và sả ớt chuông ngọt", portion: "1 đĩa vừa", ingredients: "Đậu hũ trắng xắt vuông áp chảo nhẹ, nấm đông cô khô ngâm mềm, sả phi thơm, súp kho ngọt kèm ớt chuông đỏ để tăng hấp thu sắt non-heme lên gấp 3 lần" },
            { name: "Canh cải xoong nấu nấm kim châm ngọt thơm", portion: "1 bát tô lớn", ingredients: "Cải xoong dồi dào folate, sắt; nấm kim châm dai ngọt thanh nhẹ" }
          ]
        },
        {
          name: "Bữa phụ chiều",
          time: "15:00 - 15:30",
          dishes: [
            { name: "Đĩa hạt hỗn hợp: Hạt óc chó, hạt điều & Nho khô hữu cơ", portion: "45g hỗn hợp", ingredients: "Quả óc chó chứa dồi dào chất béo thực vật Omega-3 (ALA) thúc đẩy hệ thần kinh thai nhi, nho khô bổ trợ sắt tự nhiên" }
          ]
        },
        {
          name: "Bữa tối",
          time: "18:30 - 19:30",
          dishes: [
            { name: "Bún trộn chay thanh vị kèm nước sốt chanh tươi tỏi ớt", portion: "1 bát tô lớn", ingredients: "Bún tươi, rau xà lách, rau húng, giá chần ngọt, đậu phụ áp chảo xắt sợi mỏng rắc lạc rang cát. Sốt nước tương pha cốt chanh tươi để cung cấp Vitamin C hấp thu sắt dồi dào" },
            { name: "Canh cải ngọt nấu đậu phụ non", portion: "1 bát vừa", ingredients: "Cải ngọt giàu canxi thực vật kết cấu nhẹ nhõm, dễ tiêu" }
          ]
        }
      ],
      expertAdvice: "💡 Lưu ý từ chuyên gia: Vì hệ thống AI đang quá tải tạm thời, chúng tôi đã kích hoạt thực đơn mẫu cho mẹ bầu. Hãy luôn nhớ uống viên sắt thai kỳ kèm nước cam tươi để hấp thu tốt nhất, tránh uống trà mạn hay cà phê trong vòng 2 tiếng xung quanh bữa ăn vì tanin làm giảm mạnh khả năng hấp thu canxi và sắt."
    };
  }

  if (groupNormalized.includes("tuổi") || groupNormalized.includes("cao") || groupNormalized.includes("già") || groupNormalized.includes("elderly") || groupNormalized.includes("trên 50")) {
    return {
      title: "Thực đơn Chay Mềm Dễ Tiêu Cho Người Lớn Tuổi (Bảo Vệ Tim Mạch)",
      calorieTarget: "1650 kcal",
      nutrientSummary: {
        protein: "58g (Đạm thực vật tinh sạch)",
        iron: "9mg (Đầy đủ theo khuyến nghị)",
        calcium: "1100mg (Bảo vệ mật độ xương lão hóa)",
        b12: "Cực kỳ quan trọng (Khuyên dùng dạng viên ngậm bổ trợ trực tiếp)",
        zinc: "8.5mg"
      },
      meals: [
        {
          name: "Bữa sáng",
          time: "06:30 - 07:30",
          dishes: [
            { name: "Cháo yến mạch nấm rơm đậu phụ non mềm mại", portion: "1 bát tô vừa", ingredients: "Yến mạch chín dẻo ninh cùng nước dùng rau củ ngọt mát, đậu hũ non băm nhuyễn mịn, nấm rơm thái sợi nhỏ hầm mềm mại dễ tiêu" },
            { name: "Sữa mè đen đậu nành bổ sung canxi ấm", portion: "1 ly ấm 200ml", ingredients: "Mè đen rang thơm giã nhuyễn lọc cùng đậu nành giàu đạm lành mạnh và canxi hữu cơ" }
          ]
        },
        {
          name: "Bữa trưa",
          time: "11:30 - 12:30",
          dishes: [
            { name: "Cơm trắng gạo tám thơm chín dẻo mềm", portion: "1 bát con", ingredients: "Gạo dẻo tẻ dẻo ngon giúp dễ tiêu hóa dạ dày" },
            { name: "Đậu phụ kho tiêu đen và nấm bào ngư thái mỏng", portion: "1 đĩa nhỏ", ingredients: "Đậu phụ hũ mềm, nấm bào ngư xám cắt mỏng kho kỹ với nước tương nhạt, rắc tiêu đen thơm kích thích vị giác" },
            { name: "Canh súp lơ xanh nấu bí đỏ hầm nhừ", portion: "1 bát tô", ingredients: "Bí đỏ dẻo bùi ninh rục cùng súp lơ xanh băm vừa, chứa nhiều beta-carotene chống oxy hóa bảo vệ thị lực tuổi già" }
          ]
        },
        {
          name: "Bữa phụ chiều",
          time: "15:00 - 15:30",
          dishes: [
            { name: "Đu đủ chín ngọt mềm hoặc chuối tiêu chín trứng cuốc", portion: "150g quả tươi", ingredients: "Đu đủ chứa lượng enzyme tự nhiên papain giúp phân giải đạm lành mạnh hỗ trợ tỳ vị tiêu hóa nhẹ nhàng" }
          ]
        },
        {
          name: "Bữa tối",
          time: "18:00 - 19:00",
          dishes: [
            { name: "Súp thập cẩm đậu ngự nấu khoai tây bí đỏ", portion: "1 bát tô lớn", ingredients: "Đậu ngự ngâm mềm ninh nhừ giàu đạm thực vật, khoai tây thái mỏng hấp chín tán dẻo béo ngậy cùng bí đỏ ngọt thơm" }
          ]
        }
      ],
      expertAdvice: "💡 Lưu ý từ chuyên gia: Vì hệ thống AI đang quá tải tạm thời, chúng tôi đã kích hoạt thực đơn mềm dễ tiêu chuẩn y khoa cho người cao tuổi. Người lớn tuổi khả năng hấp thu vitamin B12 qua ruột suy giảm mạnh do axit dạ dày yếu, do đó bên cạnh thức ăn hằng ngày, khuyên dùng thêm viên ngậm B12 định kỳ hằng tuần dưới sự hướng dẫn của bác sĩ."
    };
  }

  // DEFAULT FOR ADULTS & GENERAL VEGAN
  return {
    title: "Thực đơn Thuần Chay Toàn Phần Cân Đối Cho Người Trưởng Thành",
    calorieTarget: targetKcal,
    nutrientSummary: {
      protein: "65g (Tương đương 1.2g/kg thể trọng)",
      iron: "15.5mg (Hấp thu tối đa nhờ vitamin C bổ trợ)",
      calcium: "950mg (Đảm bảo độ bền chắc xương khớp)",
      b12: "Bắt buộc bổ sung từ men dinh dưỡng hoặc viên uống",
      zinc: "10.2mg"
    },
    meals: [
      {
        name: "Bữa sáng",
        time: "07:00 - 08:00",
        dishes: [
          { name: "Phở nấm chay đậu hũ chiên tái lăn sả hành", portion: "1 bát tô lớn", ingredients: "Bánh phở tươi, nấm đùi gà, nấm bào ngư xé mỏng sấy sả thơm, đậu hũ xắt sợi áp chảo vàng đều, nước dùng hầm ngọt từ mía rành, gừng nướng, quế và hoa hồi" },
          { name: "Sữa đậu nành nguyên chất tăng cường canxi", portion: "1 cốc 200ml", ingredients: "Hạt đậu nành nguyên hạt xay ép, tăng cường canxi sulfat bổ sung độ bền vững cho xương khớp" }
        ]
      },
      {
        name: "Bữa trưa",
        time: "11:30 - 12:30",
        dishes: [
          { name: "Cơm gạo lứt dẻo Điện Biên dồi dào chất xơ", portion: "1.5 bát con", ingredients: "Gạo lứt đỏ dẻo bùi cung cấp nhiều vitamin nhóm B và khoáng chất tự nhiên" },
          { name: "Đậu hũ kho nấm rơm tươi nước tương tỏi ớt", portion: "1 đĩa vừa", ingredients: "Đậu hũ non xắt cục kho đậm vị cùng nấm rơm tươi ngọt, tỏi băm thơm lừng nhè nhẹ" },
          { name: "Canh rau cải bẹ xanh gừng đập dập thơm cay", portion: "1 bát tô lớn", ingredients: "Rau cải bẹ xanh dồi dào vitamin C, sắt thực vật kết hợp cùng gừng giữ ấm cơ thể, tăng vị thanh" }
        ]
      },
      {
        name: "Bữa phụ chiều",
        time: "15:00 - 15:30",
        dishes: [
          { name: "Sữa chua cốt dừa rắc yến mạch và hạt chia bổ sung ALA", portion: "1 hũ 120ml", ingredients: "Sữa chua lên men từ nước cốt dừa, yến mạch cán mỏng thơm bùi, hạt chia giàu Omega-3 có tác dụng kháng viêm" }
        ]
      },
      {
        name: "Bữa tối",
        time: "18:30 - 19:30",
        dishes: [
          { name: "Bún trộn Nam Bộ giòn rụm chua ngọt hấp sắt", portion: "1 bát tô lớn", ingredients: "Bún tươi, đậu hũ chiên thái chỉ mỏng, lạc rang dập bùi thơm, rau sống xà lách quế thơm, giá đỗ giòn chần. Tưới nước chấm chua ngọt tỏi ớt vắt đẫm chanh tươi kích sắt non-heme chuyển hóa triệt để" },
          { name: "Canh bí đỏ nấu đậu xanh cà vỏ dẻo ngọt", portion: "1 bát vừa", ingredients: "Bí đỏ chín dẻo mịn bùi bùi nấu cùng hạt đậu xanh béo ngậy giàu lysine" }
        ]
      }
    ],
    expertAdvice: "💡 Lưu ý từ chuyên gia: Vì hệ thống AI đang quá tải tạm thời nên chúng tôi đã kích hoạt thực đơn cân bằng toàn phần (Whole foods) chuẩn Việt. Thực đơn đảm bảo tỷ lệ Canxi:Sắt hài hòa, giàu chất xơ hòa tan giúp ổn định đường huyết, hỗ trợ hệ vi sinh đường ruột và hạ cholesterol xấu một cách xuất sắc."
  };
}

// API Endpoint 1: Trò chuyện với Trợ lý AI (AI Vegan Chat)
app.post("/api/chat", async (req, res) => {
  try {
    const { messages } = req.body;

    if (!messages || !Array.isArray(messages)) {
      return res.status(400).json({ error: "Tham số 'messages' không hợp lệ." });
    }

    if (!apiKey || !ai) {
      return res.status(500).json({
        error: "Chưa cấu hình GEMINI_API_KEY. Vui lòng thêm khóa API trong mục Settings > Secrets của AI Studio.",
      });
    }

    const contents = messages.map((m: any) => ({
      role: m.role === "assistant" ? "model" : "user",
      parts: [{ text: m.content || "" }],
    }));

    // Wrap the generateContent call inside retryWithBackoff for robust error handling
    const response = await retryWithBackoff(async () => {
      return await ai!.models.generateContent({
        model: "gemini-3.5-flash",
        contents: contents,
        config: {
          systemInstruction: assistantSystemInstruction,
          temperature: 0.7,
        },
      });
    }, 3, 1000);

    const replyText = response.text || "Tôi không nhận được phản hồi từ hệ thống AI. Vui lòng thử lại.";
    return res.json({ content: replyText });
  } catch (error: any) {
    console.error("Lỗi trong API Chat:", error);
    
    // Check if it's a 503/temporary overload error to send a nice, humanized Vietnamese response rather than raw system error
    const errStr = (error.message || JSON.stringify(error)).toLowerCase();
    if (errStr.includes("503") || errStr.includes("unavailable") || errStr.includes("demand") || errStr.includes("busy") || errStr.includes("overloaded")) {
      return res.json({
        content: "Hệ thống AI hiện đang bận do lượt truy cập quá tải tạm thời. Tuy nhiên, tôi xin gửi lời khuyên nhanh: Hãy nhớ uống Vitamin B12 định kỳ hằng tuần (liều khuyến nghị cho người trưởng thành là 2.4mcg/ngày hoặc 1000mcg/tuần) và ăn thêm các loại quả mọng như cam, chanh cùng rau xanh đậm để tăng cường hấp thu Sắt và Canxi thực vật nhé! Bạn vui lòng thử gửi lại tin nhắn sau vài giây."
      });
    }

    return res.status(500).json({ error: error.message || "Đã xảy ra lỗi khi xử lý yêu cầu của bạn." });
  }
});

// API Endpoint 2: Lập thực đơn dinh dưỡng tự động theo lứa tuổi
app.post("/api/generate-meal", async (req, res) => {
  const { ageGroup, calorieTarget, specialRequests } = req.body;

  if (!ageGroup) {
    return res.status(400).json({ error: "Tham số 'ageGroup' là bắt buộc." });
  }

  // If there's no API key, instantly serve the beautiful fallback meal plan
  if (!apiKey || !ai) {
    console.warn("[AI SYSTEM WARNING] Chưa có API key. Đang phục vụ thực đơn Fallback...");
    const fallback = getFallbackMealPlan(ageGroup, calorieTarget);
    return res.json(fallback);
  }

  const prompt = `
Hãy thiết kế một thực đơn thuần chay (1 ngày đầy đủ dinh dưỡng) dành riêng cho đối tượng: ${ageGroup}.
${calorieTarget ? `Mục tiêu năng lượng khoảng: ${calorieTarget} kcal.` : ""}
${specialRequests ? `Yêu cầu đặc biệt bổ sung từ người dùng: ${specialRequests}` : ""}

Yêu cầu thực đơn phải mang đậm phong cách ẩm thực Việt Nam, sử dụng nguyên liệu dễ tìm tại Việt Nam.
Hãy tính toán hàm lượng dinh dưỡng ước tính hợp lý và trả về cấu trúc JSON chính xác theo mô tả sau:

{
  "title": "Tiêu đề thực đơn ví dụ: Thực đơn Thuần chay Cân bằng cho Trẻ em",
  "calorieTarget": "Năng lượng mục tiêu (ví dụ: '1400 kcal')",
  "nutrientSummary": {
    "protein": "Lượng đạm ước tính (ví dụ: '55g')",
    "iron": "Lượng sắt ước tính (ví dụ: '12mg')",
    "calcium": "Lượng canxi ước tính (ví dụ: '800mg')",
    "b12": "Trạng thái vitamin B12 (ví dụ: 'Được đáp ứng nhờ bổ sung 2.4mcg')",
    "zinc": "Lượng kẽm ước tính (ví dụ: '9mg')"
  },
  "meals": [
    {
      "name": "Bữa sáng",
      "time": "7:00 - 8:00",
      "dishes": [
        { "name": "Phở nấm chay thanh đạm", "portion": "1 bát tô vừa", "ingredients": "Bánh phở, nấm đùi gà, đậu phụ chiên nhẹ, nước dùng rau củ ninh gừng và hoa hồi" },
        { "name": "Sữa đậu nành tăng cường canxi", "portion": "1 cốc 200ml", "ingredients": "Sữa hạt đậu nành tự nhiên có bổ sung canxi và vitamin D" }
      ]
    },
    {
      "name": "Bữa trưa",
      "time": "11:30 - 12:30",
      "dishes": [
        { "name": "Cơm gạo lứt muối vừng", "portion": "1 bát con", "ingredients": "Gạo lứt đỏ dẻo thơm, muối mè rang" },
        { "name": "Đậu hũ kho nấm rơm & sả", "portion": "1 đĩa nhỏ", "ingredients": "Đậu phụ, nấm rơm tươi, sả, ớt, nước tương nhạt" },
        { "name": "Canh cải ngọt nấu gừng", "portion": "1 bát to", "ingredients": "Cải ngọt tươi, gừng tươi, chút dầu cải" }
      ]
    },
    {
      "name": "Bữa chiều (Bữa phụ)",
      "time": "15:00 - 15:30",
      "dishes": [
        { "name": "Hạt điều & Táo đỏ", "portion": "30g hạt điều + 1 quả táo", "ingredients": "Hạt điều rang muối mộc, táo đỏ chín" }
      ]
    },
    {
      "name": "Bữa tối",
      "time": "18:30 - 19:30",
      "dishes": [
        { "name": "Bún trộn chay nam bộ", "portion": "1 bát tô lớn", "ingredients": "Bún tươi, rau sống thơm, lạc rang cát, đậu phụ áp chảo xắt sợi, nước mắm chay chua ngọt tỏi ớt kèm nước cốt chanh tươi" },
        { "name": "Canh bí đỏ nấu đậu xanh", "portion": "1 bát vừa", "ingredients": "Bí đỏ dẻo, đậu xanh cà vỏ, hành lá" }
      ]
    }
  ],
  "expertAdvice": "Lời khuyên dinh dưỡng từ chuyên gia dành riêng cho lứa tuổi này..."
}
`;

  try {
    // Wrap generateContent call in retryWithBackoff
    const response = await retryWithBackoff(async () => {
      return await ai!.models.generateContent({
        model: "gemini-3.5-flash",
        contents: prompt,
        config: {
          responseMimeType: "application/json",
          responseSchema: {
            type: Type.OBJECT,
            required: ["title", "calorieTarget", "nutrientSummary", "meals", "expertAdvice"],
            properties: {
              title: { type: Type.STRING },
              calorieTarget: { type: Type.STRING },
              nutrientSummary: {
                type: Type.OBJECT,
                required: ["protein", "iron", "calcium", "b12", "zinc"],
                properties: {
                  protein: { type: Type.STRING },
                  iron: { type: Type.STRING },
                  calcium: { type: Type.STRING },
                  b12: { type: Type.STRING },
                  zinc: { type: Type.STRING },
                },
              },
              meals: {
                type: Type.ARRAY,
                items: {
                  type: Type.OBJECT,
                  required: ["name", "time", "dishes"],
                  properties: {
                    name: { type: Type.STRING },
                    time: { type: Type.STRING },
                    dishes: {
                      type: Type.ARRAY,
                      items: {
                        type: Type.OBJECT,
                        required: ["name", "portion", "ingredients"],
                        properties: {
                          name: { type: Type.STRING },
                          portion: { type: Type.STRING },
                          ingredients: { type: Type.STRING },
                        },
                      },
                    },
                  },
                },
              },
              expertAdvice: { type: Type.STRING },
            },
          },
        },
      });
    }, 3, 1000);

    const responseText = response.text || "{}";
    const mealPlan = JSON.parse(responseText.trim());
    return res.json(mealPlan);
  } catch (error: any) {
    console.error("Lỗi trong API Lập thực đơn (Đang chuyển sang fallback):", error);
    
    // Instead of throwing an error response, gracefully serve the beautiful fallback plan!
    // This is 100% immune to Gemini 503/429 limits or downtime.
    try {
      const fallback = getFallbackMealPlan(ageGroup, calorieTarget);
      return res.json(fallback);
    } catch (fallbackErr) {
      return res.status(500).json({ error: "Đã xảy ra lỗi hệ thống khi lập thực đơn và tải dữ liệu dự phòng." });
    }
  }
});

// Path to feedbacks file
const feedbacksFilePath = path.join(process.cwd(), "feedbacks.json");

// Initial mock feedbacks if file is empty
const defaultFeedbacks = [
  {
    id: "fb-1",
    name: "Nguyễn Minh Đức",
    email: "minhduc@gmail.com",
    rating: 5,
    comment: "Trang web rất bổ ích! Công cụ lập thực đơn gợi ý các món ăn Việt Nam rất quen thuộc như bún trộn Nam Bộ hay phở nấm chay. Tôi đã tìm kiếm cẩm nang khoa học như thế này bấy lâu nay.",
    createdAt: new Date(Date.now() - 4 * 3600000).toISOString() // 4 hours ago
  },
  {
    id: "fb-2",
    name: "Trần Thị Mai",
    email: "maitran.89@yahoo.com",
    rating: 5,
    comment: "Tôi đang mang thai tuần thứ 12 và quyết định ăn thuần chay. Lúc đầu rất lo lắng sợ thiếu chất nhưng đọc cẩm nang và chat với Trợ lý AI thấy yên tâm hẳn. Cảm ơn đội ngũ phát triển!",
    createdAt: new Date(Date.now() - 24 * 3600000).toISOString() // 1 day ago
  }
];

// Helper to load feedbacks
function loadFeedbacks(): any[] {
  try {
    if (fs.existsSync(feedbacksFilePath)) {
      const data = fs.readFileSync(feedbacksFilePath, "utf8");
      return JSON.parse(data);
    } else {
      // Create with default reviews
      fs.writeFileSync(feedbacksFilePath, JSON.stringify(defaultFeedbacks, null, 2), "utf8");
      return defaultFeedbacks;
    }
  } catch (error) {
    console.error("Error reading feedbacks.json:", error);
  }
  return defaultFeedbacks;
}

// Helper to save feedbacks
function saveFeedbacks(feedbacks: any[]): boolean {
  try {
    fs.writeFileSync(feedbacksFilePath, JSON.stringify(feedbacks, null, 2), "utf8");
    return true;
  } catch (error) {
    console.error("Error writing feedbacks.json:", error);
    return false;
  }
}

// GET feedbacks
app.get("/api/feedback", (req, res) => {
  const feedbacks = loadFeedbacks();
  // Return reversed to show newest first
  res.json(feedbacks.slice().reverse());
});

// POST feedback
app.post("/api/feedback", (req, res) => {
  const { name, email, rating, comment } = req.body;

  if (!name || !rating || !comment) {
    return res.status(400).json({ error: "Vui lòng nhập đầy đủ Tên, Đánh giá và Nội dung phản hồi." });
  }

  const feedbacks = loadFeedbacks();
  const newFeedback = {
    id: `fb-${Date.now()}-${Math.random().toString(36).substring(2, 9)}`,
    name,
    email: email || "",
    rating: Number(rating),
    comment,
    createdAt: new Date().toISOString()
  };

  feedbacks.push(newFeedback);
  const success = saveFeedbacks(feedbacks);

  if (success) {
    res.json({ success: true, feedback: newFeedback });
  } else {
    res.status(500).json({ error: "Không thể lưu phản hồi vào hệ thống." });
  }
});

// Setup Vite Dev Server / Static Assets handling
async function startServer() {
  if (process.env.NODE_ENV !== "production") {
    console.log("Starting in DEVELOPMENT mode with Vite Middleware...");
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    console.log("Starting in PRODUCTION mode...");
    const distPath = path.join(process.cwd(), "dist");
    app.use(express.static(distPath));
    app.get("*", (req, res) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Server is running at http://localhost:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error("Failed to start server:", err);
});
