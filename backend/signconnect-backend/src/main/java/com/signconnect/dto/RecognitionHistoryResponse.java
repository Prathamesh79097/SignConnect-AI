
package com.signconnect.dto;

import java.math.BigDecimal;
import java.time.LocalDateTime;

public record RecognitionHistoryResponse(
        Long recognitionId,
        Long conversationId,
        String recognizedText,
        String recognitionType,
        BigDecimal confidenceScore,
        String detectedLanguage,
        String modelName,
        LocalDateTime createdAt
) {
}
